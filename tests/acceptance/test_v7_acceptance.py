"""Locked adversarial acceptance tests for infer-bench v7 (V7A / V7B / V7C).

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench.parity_dashboard import (
    detect_parity_report,
    load_parity_report,
    render_parity_html,
    write_parity_html,
)
from infer_bench.real_target import (
    LlamaServerConfig,
    build_llama_server_command,
    compute_file_sha256,
    load_trace,
    probe_target,
    resolve_openai_endpoint,
    resolve_server_root_endpoint,
    run_real_benchmark,
    write_trace,
)
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    DatasetSample,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    RequestTraceRecord,
    ScenarioConfig,
    SimSummarySnapshot,
    TraceProvenance,
)
from infer_bench.sim_bridge import (
    build_ladder_parity_report,
    build_single_parity_report,
    render_parity_markdown,
    run_llm_server_replay,
    trace_to_sim_requests,
    write_parity_artifacts,
)


def _stats(p50: float, p95: float) -> LatencyStats:
    return LatencyStats(
        count=4,
        mean=(p50 + p95) / 2.0,
        p50=p50,
        p95=p95,
        p99=p95 * 1.05,
        min=p50 * 0.8,
        max=p95 * 1.1,
    )


def _sample_trace(
    *,
    scenario: str = "burst-24",
    duration_s: float = 4.0,
    tok_s: float = 500.0,
    ttft_p50: float = 100.0,
    ttft_p95: float = 200.0,
    tpot_values: tuple[float, ...] = (10.0, 10.0, 12.0, 12.0),
    e2e_p95: float = 1000.0,
    secret: str = "",
) -> BenchmarkTrace:
    url = f"http://127.0.0.1:8099?token={secret}" if secret else "http://127.0.0.1:8099"
    requests = [
        RequestTraceRecord(
            request_id=f"r{i:02d}",
            arrival_offset_ms=float(i * 15),
            ok=True,
            prompt_tokens=256,
            output_tokens=64,
            cached_tokens=128 if i > 0 else 0,
            ttft_ms=ttft_p50 if i < 2 else ttft_p95,
            first_content_ms=(ttft_p50 if i < 2 else ttft_p95) + 12.0,
            tpot_ms=tpot_values[i % len(tpot_values)],
            itl_ms=[tpot_values[i % len(tpot_values)]] * 3,
            e2e_ms=e2e_p95,
            reasoning_chunks=2,
            content_chunks=6,
            prefix_group="shared" if i > 0 else "unique",
            prefix_tokens=128 if i > 0 else None,
        )
        for i in range(4)
    ]
    report = BenchmarkReport(
        scenario=scenario,
        target_url=url,
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=0.0,
        duration_s=duration_s,
        rps=4.0 / duration_s,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p50, ttft_p95),
        itl_ms=_stats(8.0, 12.0),
        e2e_ms=_stats(800.0, e2e_p95),
        errors={},
    )
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=scenario,
        target_url=url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            runtime_version="1.1.1",
            model="qwen2.5-0.5b-instruct-q4_k_m",
            model_sha256="deadbeef" * 8,
            server_args={"parallel": 8, "ctx_size": 16384},
            temperature=0.0,
            cache_prompt=True,
            ttft_mode="first_non_empty",
        ),
        report=report,
        requests=requests,
    )


def _sample_sim(
    strategy: str = "continuous-batching",
    *,
    makespan_ms: float = 3600.0,
    tok_s: float = 550.0,
    ttft_p50: float = 110.0,
    ttft_p95: float = 210.0,
    tpot_p50: float = 10.0,
    e2e_p95: float = 950.0,
    cost_model_version: str = "measured-m5-q4-0.5b",
) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy=strategy,
        simulated=True,
        cost_model_version=cost_model_version,
        total_requests=4,
        completed_requests=4,
        makespan_ms=makespan_ms,
        rps=4000.0 / makespan_ms,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=tpot_p50 * 1.2,
        e2e_p95_ms=e2e_p95,
        avg_decode_batch_size=3.2,
        prefix_token_hit_rate=0.375,
        kv_peak_physical_blocks=128,
    )


# --------------------------------------------------------------------------- V7A (Claude Code)


@pytest.mark.v7_real_target
async def test_v7a_real_target_endpoints_probe_reasoning_ttft_and_trace_roundtrip(
    tmp_path: Path,
) -> None:
    # 1. OpenAI endpoint normalization (never duplicate /v1).
    assert (
        resolve_openai_endpoint("http://127.0.0.1:8099", "chat/completions")
        == "http://127.0.0.1:8099/v1/chat/completions"
    )
    assert (
        resolve_openai_endpoint("https://opencode.ai/zen/go/v1/", "chat/completions")
        == "https://opencode.ai/zen/go/v1/chat/completions"
    )
    assert (
        resolve_openai_endpoint("https://api.openai.com/v1", "models")
        == "https://api.openai.com/v1/models"
    )
    assert (
        resolve_server_root_endpoint("http://127.0.0.1:8099/v1/", "/health")
        == "http://127.0.0.1:8099/health"
    )

    # 2. SHA-256 & llama-server command builder.
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"gguf-v7-acceptance-bytes")
    expected_sha = hashlib.sha256(b"gguf-v7-acceptance-bytes").hexdigest()
    assert compute_file_sha256(fake_gguf) == expected_sha

    cmd = build_llama_server_command(
        LlamaServerConfig(
            model_path=fake_gguf,
            host="127.0.0.1",
            port=8099,
            parallel=8,
            ctx_size=16384,
            gpu_layers=99,
            cache_prompt=False,
            slots=True,
            alias="qwen-0.5b",
        )
    )
    assert cmd[0] == "llama-server"
    assert "-m" in cmd and str(fake_gguf) in cmd
    assert "--no-cache-prompt" in cmd
    assert "--slots" in cmd
    assert "-np" in cmd and "8" in cmd

    # 3. Local fake OpenAI / llama-server streaming target with reasoning_content + usage.
    secret = "sk-v7a-real-target-secret-42"
    captured_bodies: list[dict[str, Any]] = []
    captured_auths: list[str | None] = []

    async def handle_models(request: web.Request) -> web.Response:
        captured_auths.append(request.headers.get("Authorization"))
        return web.json_response(
            {"object": "list", "data": [{"id": "qwen2.5-0.5b-instruct-q4_k_m"}]}
        )

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle_slots(_request: web.Request) -> web.Response:
        return web.json_response(
            [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": True}]
        )

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        captured_auths.append(request.headers.get("Authorization"))
        body = await request.json()
        captured_bodies.append(body)

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)

        # First chunk is reasoning_content after 15ms; content arrives 35ms later.
        await asyncio.sleep(0.015)
        frames = [
            {"choices": [{"delta": {"reasoning_content": "think-1"}}]},
        ]
        for frame in frames:
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
        await asyncio.sleep(0.035)
        for text in ("Hello", " world"):
            frame = {"choices": [{"delta": {"content": text}}]}
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
            await asyncio.sleep(0.010)

        usage_frame = {
            "choices": [],
            "usage": {
                "prompt_tokens": 128,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 64},
            },
        }
        await resp.write(f"data: {json.dumps(usage_frame)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/slots", handle_slots)
    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}"

        info = await probe_target(base_url, api_key=secret)
        assert info.healthy is True
        assert info.models == ["qwen2.5-0.5b-instruct-q4_k_m"]
        assert info.runtime == "llama-server"
        assert info.slots_total == 2
        assert info.slots_idle == 1

        samples = [
            DatasetSample(
                sample_id="s-0",
                prompt="Explain continuous batching.",
                system_prompt="Be concise.",
                char_len=28,
                bucket="short",
                prefix_group="shared",
            ),
            DatasetSample(
                sample_id="s-1",
                prompt="Explain paged KV cache.",
                system_prompt="Be concise.",
                char_len=23,
                bucket="short",
                prefix_group="shared",
            ),
        ]
        scenario = ScenarioConfig(
            name="v7a-real-smoke",
            model="qwen2.5-0.5b-instruct-q4_k_m",
            num_requests=2,
            max_concurrency=2,
            max_tokens=16,
            timeout_s=5.0,
            include_usage=True,
            extra_headers={"X-Opencode-Session": "ses_v7_test"},
        )

        # Default ttft_mode="first_non_empty": reasoning triggers TTFT before content.
        trace = await run_real_benchmark(
            scenario,
            f"{base_url}/v1",
            api_key=secret,
            samples=samples,
            temperature=0.0,
            cache_prompt=False,
        )
        assert trace.provenance.source == "measured"
        assert trace.provenance.ttft_mode == "first_non_empty"
        assert trace.report.completed_requests == 2
        assert trace.report.failed_requests == 0
        assert len(trace.requests) == 2
        for rec in trace.requests:
            assert rec.ok is True
            assert rec.prompt_tokens == 128
            assert rec.output_tokens == 4
            assert rec.cached_tokens == 64
            assert rec.reasoning_chunks == 1
            assert rec.content_chunks == 2
            assert rec.ttft_ms is not None and rec.first_content_ms is not None
            assert rec.ttft_ms < rec.first_content_ms - 15.0
            assert rec.tpot_ms is not None and rec.tpot_ms > 0.0
            assert rec.prefix_group == "shared"

        assert all(auth == f"Bearer {secret}" for auth in captured_auths)
        assert captured_bodies[0]["temperature"] == 0.0
        assert captured_bodies[0]["cache_prompt"] is False
        assert captured_bodies[0]["stream_options"] == {"include_usage": True}
        assert captured_bodies[0]["messages"][0]["role"] == "system"

        # content_only mode: TTFT waits for delta.content.
        content_only_trace = await run_real_benchmark(
            scenario,
            base_url,
            api_key=secret,
            samples=samples[:1],
            ttft_mode="content_only",
        )
        only_rec = content_only_trace.requests[0]
        assert only_rec.ttft_ms is not None and only_rec.first_content_ms is not None
        assert only_rec.ttft_ms == pytest.approx(only_rec.first_content_ms, abs=1.5)

        # Trace JSON roundtrip + secret redaction.
        trace_with_secret = BenchmarkTrace(
            schema_version=trace.schema_version,
            scenario=f"secret-{secret}",
            target_url=trace.target_url,
            provenance=trace.provenance,
            report=trace.report,
            requests=trace.requests,
        )
        out_path = tmp_path / "traces" / "trace.json"
        written = write_trace(trace_with_secret, out_path, api_key=secret)
        assert written == out_path
        raw_text = out_path.read_text(encoding="utf-8")
        assert secret not in raw_text
        loaded = load_trace(out_path)
        assert loaded.report.completed_requests == 2
        assert len(loaded.requests) == 2
    finally:
        await runner.cleanup()


# --------------------------------------------------------------------------- V7B (Codex CLI)


@pytest.mark.v7_sim_bridge
def test_v7b_sim_bridge_trace_conversion_replay_parity_and_redteam(tmp_path: Path) -> None:
    secret = "sk-v7b-parity-secret-777"
    trace = _sample_trace(secret=secret)

    sim_reqs = trace_to_sim_requests(trace)
    assert len(sim_reqs) == 4
    assert sim_reqs[0]["id"] == "r00"
    assert sim_reqs[0]["promptTokens"] == 256
    assert sim_reqs[0]["maxNewTokens"] == 64
    assert sim_reqs[1]["prefix"] == {"key": "shared", "tokens": 128}

    # Missing prompt_tokens must fail-closed.
    broken_trace = _sample_trace()
    broken_trace.requests[0].prompt_tokens = None
    with pytest.raises(ValueError):
        trace_to_sim_requests(broken_trace)

    # Fake replay CLI script for deterministic offline testing.
    fake_replay = tmp_path / "fake_replay.py"
    fake_replay.write_text(
        """
import json, sys
payload = json.loads(sys.stdin.read())
mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
out = {
    "schemaVersion": "1.0",
    "simulated": mode == "ok",
    "costModelVersion": payload.get("profile", "measured-m5-q4-0.5b"),
    "costModelNote": "SIMULATED",
    "requestCount": len(payload["requests"]),
    "runs": [
        {
            "strategy": "continuous-batching",
            "summary": {
                "strategy": "continuous-batching",
                "simulated": mode == "ok",
                "totalRequests": len(payload["requests"]),
                "completedRequests": len(payload["requests"]),
                "makespanMs": 3600.0,
                "throughputRequestsPerSecond": 1.11,
                "throughputOutputTokensPerSecond": 550.0,
                "ttftMs": {
                    "count": 4, "mean": 150.0, "p50": 110.0,
                    "p95": 210.0, "p99": 220.0, "max": 230.0,
                },
                "tpotMs": {
                    "count": 4, "mean": 10.5, "p50": 10.0,
                    "p95": 12.0, "p99": 12.5, "max": 13.0,
                },
                "e2eMs": {
                    "count": 4, "mean": 880.0, "p50": 850.0,
                    "p95": 950.0, "p99": 980.0, "max": 990.0,
                },
                "avgDecodeBatchSize": 3.2,
                "prefixCache": {"tokenHitRate": 0.375},
                "kvPeakPhysicalBlocks": 128,
            },
        },
        {
            "strategy": "fcfs",
            "summary": {
                "strategy": "fcfs",
                "simulated": mode == "ok",
                "totalRequests": len(payload["requests"]),
                "completedRequests": len(payload["requests"]),
                "makespanMs": 9000.0,
                "throughputRequestsPerSecond": 0.44,
                "throughputOutputTokensPerSecond": 220.0,
                "ttftMs": {
                    "count": 4, "mean": 400.0, "p50": 350.0,
                    "p95": 600.0, "p99": 650.0, "max": 700.0,
                },
                "tpotMs": {"count": 4, "mean": 8.0, "p50": 8.0, "p95": 8.0, "p99": 8.0, "max": 8.0},
                "e2eMs": {
                    "count": 4, "mean": 2200.0, "p50": 2100.0,
                    "p95": 2500.0, "p99": 2600.0, "max": 2700.0,
                },
                "avgDecodeBatchSize": 1.0,
                "prefixCache": {"tokenHitRate": 0.375},
                "kvPeakPhysicalBlocks": 64,
            },
        },
    ],
}
print(json.dumps(out))
""".strip(),
        encoding="utf-8",
    )

    sim_runs = run_llm_server_replay(
        sim_reqs,
        llm_server_dir=tmp_path,
        replay_cmd=[sys.executable, str(fake_replay), "ok"],
    )
    assert "continuous-batching" in sim_runs and "fcfs" in sim_runs
    assert sim_runs["continuous-batching"].simulated is True

    # Must reject simulated=False honesty violation.
    with pytest.raises(ValueError):
        run_llm_server_replay(
            sim_reqs,
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, str(fake_replay), "fake"],
        )

    # Single parity report: passing vs failing gate.
    pass_report = build_single_parity_report(
        trace,
        sim_runs,
        rules=ParityRules(max_makespan_err_pct=15.0, max_ttft_p50_err_pct=15.0),
    )
    assert pass_report.kind == "single"
    assert pass_report.passed is True
    delta_map = {d.metric: d for d in pass_report.deltas}
    assert delta_map["makespan_ms"].rel_error_pct == pytest.approx(-10.0, abs=0.5)
    assert delta_map["ttft_p50_ms"].rel_error_pct == pytest.approx(10.0, abs=0.5)

    fail_report = build_single_parity_report(
        trace,
        sim_runs,
        rules=ParityRules(max_makespan_err_pct=5.0),
    )
    assert fail_report.passed is False
    assert fail_report.failures

    # Ladder parity report: real peaks at c=8, sim peaks at c=16.
    ladder_traces = {
        1: _sample_trace(scenario="c1", tok_s=220.0, ttft_p95=75.0),
        8: _sample_trace(scenario="c8", tok_s=760.0, ttft_p95=440.0),
        16: _sample_trace(scenario="c16", tok_s=730.0, ttft_p95=750.0),
    }
    ladder_sims = {
        1: {"continuous-batching": _sample_sim(tok_s=225.0, ttft_p95=70.0)},
        8: {"continuous-batching": _sample_sim(tok_s=1100.0, ttft_p95=320.0)},
        16: {"continuous-batching": _sample_sim(tok_s=1300.0, ttft_p95=520.0)},
    }
    ladder = build_ladder_parity_report(ladder_traces, ladder_sims)
    assert ladder.kind == "ladder"
    assert [step.concurrency for step in ladder.steps] == [1, 8, 16]
    assert ladder.measured_peak_concurrency == 8
    assert ladder.simulated_peak_concurrency == 16

    # Markdown + artifact writing + secret redaction.
    md = render_parity_markdown(pass_report, api_key=secret)
    assert "MEASURED" in md.upper() and "SIMULATED" in md.upper()
    assert secret not in md
    json_path, md_path = write_parity_artifacts(pass_report, tmp_path / "out", api_key=secret)
    assert secret not in json_path.read_text(encoding="utf-8")
    assert secret not in md_path.read_text(encoding="utf-8")
    loaded_parity = ParityReport.from_dict(json.loads(json_path.read_text(encoding="utf-8")))
    assert loaded_parity.kind == "single"


@pytest.mark.v7_sim_bridge
def test_v7b_parity_audit_script_passes_and_writes_json(tmp_path: Path) -> None:
    json_out = tmp_path / "v7_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/v7_sim_parity_audit.py",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    names = {item["name"] for item in data["checks"]}
    assert {
        "missing_token_counts_fail_closed",
        "simulated_label_enforcement",
        "parity_math_and_gate_invariants",
        "secret_redaction_audit",
    }.issubset(names)
    assert all(item["passed"] is True for item in data["checks"])


# --------------------------------------------------------------------------- V7C (pi)


@pytest.mark.v7_dashboard
def test_v7c_parity_dashboard_renders_single_and_ladder_offline_with_xss_and_secret_safety(
    tmp_path: Path,
) -> None:
    secret = "sk-v7c-dashboard-secret-999"
    trace = _sample_trace(secret=secret)

    single_report = ParityReport(
        schema_version="1.0",
        kind="single",
        title='Burst <script>alert("xss")</script>',
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=trace.provenance,
        passed=False,
        rules=ParityRules(max_makespan_err_pct=5.0),
        measured_report=trace.report,
        simulated_cb=_sample_sim("continuous-batching"),
        simulated_fcfs=_sample_sim("fcfs", makespan_ms=9000.0, tok_s=220.0),
        deltas=[
            ParityMetricDelta("makespan_ms", 4000.0, 3600.0, -400.0, -10.0),
            ParityMetricDelta("ttft_p50_ms", 100.0, 110.0, 10.0, 10.0),
            ParityMetricDelta("tpot_p50_ms", 11.0, 10.0, -1.0, -9.09),
        ],
        failures=[f"makespan_ms err 10.0% > 5.0% ({secret})"],
        notes=["Single burst comparison aligned on per-request TPOT."],
    )

    ladder_report = ParityReport(
        schema_version="1.0",
        kind="ladder",
        title='Ladder <img src=x onerror="evil()">',
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=trace.provenance,
        passed=True,
        steps=[
            ParityStepComparison(
                concurrency=1,
                measured_rps=0.4,
                measured_tok_s=227.1,
                measured_ttft_p50_ms=70.0,
                measured_ttft_p95_ms=72.0,
                measured_tpot_p50_ms=4.44,
                measured_e2e_p95_ms=636.0,
                simulated_cb=_sample_sim(tok_s=228.0, ttft_p95=70.0),
            ),
            ParityStepComparison(
                concurrency=8,
                measured_rps=2.1,
                measured_tok_s=762.9,
                measured_ttft_p50_ms=410.0,
                measured_ttft_p95_ms=442.0,
                measured_tpot_p50_ms=9.12,
                measured_e2e_p95_ms=1599.0,
                simulated_cb=_sample_sim(tok_s=1100.0, ttft_p95=320.0),
            ),
            ParityStepComparison(
                concurrency=16,
                measured_rps=1.9,
                measured_tok_s=730.5,
                measured_ttft_p50_ms=700.0,
                measured_ttft_p95_ms=751.0,
                measured_tpot_p50_ms=18.13,
                measured_e2e_p95_ms=3053.0,
                simulated_cb=_sample_sim(tok_s=1308.0, ttft_p95=520.0),
            ),
        ],
        measured_peak_concurrency=8,
        simulated_peak_concurrency=16,
    )

    assert detect_parity_report(single_report.to_dict()) is True
    assert detect_parity_report(ladder_report.to_dict()) is True
    assert detect_parity_report(trace.report.to_dict()) is False
    assert detect_parity_report({"unrelated": 1}) is False

    external_asset_re = re.compile(
        r"""(?:<script[^>]+src=|<link[^>]+href=|@import\s+url\()\s*['"]?https?://""",
        re.IGNORECASE,
    )

    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace.to_dict()), encoding="utf-8")

    for name, report, use_trace in (
        ("single", single_report, True),
        ("ladder", ladder_report, False),
    ):
        in_path = tmp_path / f"{name}.json"
        out_path = tmp_path / "dash" / f"{name}.html"
        in_path.write_text(json.dumps(report.to_dict()), encoding="utf-8")

        loaded = load_parity_report(in_path)
        assert loaded.kind == name

        written = write_parity_html(
            in_path,
            out_path,
            trace_path=trace_path if use_trace else None,
            title='Parity <script>bad()</script>',
            api_key=secret,
        )
        assert written == out_path
        html_text = out_path.read_text(encoding="utf-8")
        assert "<!doctype html>" in html_text.lower()
        assert "<svg" in html_text.lower()
        assert external_asset_re.search(html_text) is None
        assert "MEASURED" in html_text.upper()
        assert "SIMULATED" in html_text.upper()
        assert "measured-m5-q4-0.5b" in html_text
        assert "<script>alert" not in html_text
        assert "<script>bad()" not in html_text
        assert '<img src=x onerror="evil()">' not in html_text
        assert secret not in html_text

    # Direct render checks for reasoning split (with trace) & peak knee labels.
    single_html = render_parity_html(single_report, trace=trace, api_key=secret)
    assert "FAIL" in single_html
    assert "reasoning" in single_html.lower()
    assert secret not in single_html

    ladder_html = render_parity_html(ladder_report, api_key=secret)
    assert "762.9" in ladder_html
    assert "1308" in ladder_html
