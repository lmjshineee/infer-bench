"""Locked adversarial acceptance tests for infer-bench v8 (V8A / V8B / V8C).

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench.calibration_dashboard import (
    detect_calibration_report,
    load_calibration_report,
    render_calibration_html,
    write_calibration_html,
)
from infer_bench.calibrator import (
    calibrate_cost_model,
    render_calibration_markdown,
    score_parity_report,
    split_fit_holdout_concurrencies,
    write_calibration_artifacts,
)
from infer_bench.ladder_runner import (
    load_ladder_manifest,
    load_ladder_traces,
    parse_ladder_concurrencies,
    run_concurrency_ladder,
    run_prefix_cache_ab,
)
from infer_bench.real_target import LlamaServerConfig
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    CalibrationReport,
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
from infer_bench.sim_bridge import build_ladder_parity_report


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


def _ground_truth_metrics(concurrency: int, cost: dict[str, float]) -> dict[str, float]:
    """Deterministic analytical response function used for V8B offline convergence tests."""
    flops_per_sec = cost["decodeFlopsPerSecond"]
    decode_base = cost["decodeBaseMs"]
    decode_per_req = cost["decodeMsPerRequest"]
    prefill_base = cost["prefillBaseMs"]
    tok_s = (flops_per_sec / 1e9) * concurrency / (1.0 + 0.1 * concurrency) * 0.4
    ttft_p95 = prefill_base + 14.0 * concurrency
    ttft_p50 = ttft_p95 * 0.8
    tpot_p50 = decode_base + decode_per_req * concurrency
    e2e_p95 = ttft_p95 + 32.0 * tpot_p50
    makespan_ms = e2e_p95 * 1.1
    return {
        "tok_s": tok_s,
        "ttft_p50": ttft_p50,
        "ttft_p95": ttft_p95,
        "tpot_p50": tpot_p50,
        "e2e_p95": e2e_p95,
        "makespan_ms": makespan_ms,
    }


def _synthetic_trace(
    concurrency: int,
    truth_cost: dict[str, float],
    *,
    secret: str = "",
) -> BenchmarkTrace:
    metrics = _ground_truth_metrics(concurrency, truth_cost)
    url = f"http://127.0.0.1:8099?api_key={secret}" if secret else "http://127.0.0.1:8099"
    output_tokens = 32
    prompt_tokens = 128
    duration_s = (4 * output_tokens) / metrics["tok_s"]
    requests = [
        RequestTraceRecord(
            request_id=f"c{concurrency}-r{i}",
            arrival_offset_ms=float(i * 5),
            ok=True,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            ttft_ms=metrics["ttft_p50"] if i < 2 else metrics["ttft_p95"],
            first_content_ms=metrics["ttft_p95"],
            tpot_ms=metrics["tpot_p50"],
            itl_ms=[metrics["tpot_p50"]] * 4,
            e2e_ms=metrics["e2e_p95"],
            reasoning_chunks=0,
            content_chunks=4,
        )
        for i in range(4)
    ]
    report = BenchmarkReport(
        scenario=f"v8-c{concurrency}",
        target_url=url,
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=0.0,
        duration_s=duration_s,
        rps=4.0 / duration_s,
        output_tokens_per_sec=metrics["tok_s"],
        ttft_ms=_stats(metrics["ttft_p50"], metrics["ttft_p95"]),
        itl_ms=_stats(metrics["tpot_p50"], metrics["tpot_p50"] * 1.1),
        e2e_ms=_stats(metrics["e2e_p95"] * 0.85, metrics["e2e_p95"]),
        errors={},
    )
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=f"v8-c{concurrency}",
        target_url=url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            model=f"qwen2.5-0.5b-{secret}" if secret else "qwen2.5-0.5b",
            model_sha256="a" * 64,
        ),
        report=report,
        requests=requests,
    )


def _write_fake_calibrator_replay(script_path: Path, log_path: Path) -> None:
    script_path.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "payload = json.loads(sys.stdin.read())",
                "reqs = payload['requests']",
                "first_id = reqs[0]['id']",
                "concurrency = int(first_id.split('-')[0][1:])",
                "cost = payload.get('engine', {}).get('cost', {})",
                f"with Path({str(log_path)!r}).open('a', encoding='utf-8') as fh:",
                "    fh.write(json.dumps({'concurrency': concurrency, 'cost': cost}) + '\\n')",
                "flops = float(cost.get('decodeFlopsPerSecond', 1000e9))",
                "decode_base = float(cost.get('decodeBaseMs', 2.67))",
                "decode_req = float(cost.get('decodeMsPerRequest', 0.086))",
                "prefill_base = float(cost.get('prefillBaseMs', 2.17))",
                "tok_s = (flops / 1e9) * concurrency / (1.0 + 0.1 * concurrency) * 0.4",
                "ttft_p95 = prefill_base + 14.0 * concurrency",
                "ttft_p50 = ttft_p95 * 0.8",
                "tpot_p50 = decode_base + decode_req * concurrency",
                "e2e_p95 = ttft_p95 + 32.0 * tpot_p50",
                "makespan_ms = e2e_p95 * 1.1",
                "has_cost = bool(cost)",
                "base_prof = payload.get('profile', 'base')",
                "version = f'{base_prof}+override' if has_cost else base_prof",
                "summary = {",
                "  'simulated': True,",
                "  'totalRequests': len(reqs),",
                "  'completedRequests': len(reqs),",
                "  'makespanMs': makespan_ms,",
                "  'throughputRequestsPerSecond': len(reqs) / (makespan_ms / 1000.0),",
                "  'throughputOutputTokensPerSecond': tok_s,",
                "  'ttftMs': {'p50': ttft_p50, 'p95': ttft_p95},",
                "  'tpotMs': {'p50': tpot_p50, 'p95': tpot_p50 * 1.1},",
                "  'e2eMs': {'p95': e2e_p95},",
                "  'avgDecodeBatchSize': float(concurrency),",
                "  'prefixCache': {'tokenHitRate': 0.0},",
                "  'kvPeakPhysicalBlocks': concurrency * 4,",
                "}",
                "print(json.dumps({",
                "  'schemaVersion': '1.0',",
                "  'simulated': True,",
                "  'costModelVersion': version,",
                "  'runs': [",
                "    {'strategy': s, 'summary': summary}",
                "    for s in payload.get('schedulers', ['continuous-batching'])",
                "  ],",
                "}))",
            ]
        ),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- V8A (Claude Code)


@pytest.mark.v8_ladder
def test_v8a_parse_ladder_concurrencies_validates_and_sorts() -> None:
    assert parse_ladder_concurrencies("8, 1, 4, 2") == [1, 2, 4, 8]
    assert parse_ladder_concurrencies([16, 2, 4]) == [2, 4, 16]

    for bad in ("", "   ", "0,2", "-1,2", "2,2", "1,foo", [], [True, 2], [2, 2], [0], [-3]):
        with pytest.raises(ValueError):
            parse_ladder_concurrencies(bad)  # type: ignore[arg-type]


@pytest.mark.v8_ladder
async def test_v8a_run_concurrency_ladder_collects_steps_manifest_and_redacts(
    tmp_path: Path,
) -> None:
    secret = "sk-v8a-ladder-secret"
    seen_cache_prompts: list[Any] = []

    async def handle_models(request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != f"Bearer {secret}":
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.json_response({"object": "list", "data": [{"id": "qwen-v8"}]})

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        if request.headers.get("Authorization") != f"Bearer {secret}":
            return web.json_response({"error": "unauthorized"}, status=401)
        body = await request.json()
        seen_cache_prompts.append(body.get("cache_prompt"))
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        frames = [
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 4}},
        ]
        for frame in frames:
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}?token={secret}"
        scenario = ScenarioConfig(
            name=f"v8a-ladder-{secret}",
            model="qwen-v8",
            num_requests=4,
            max_concurrency=99,
            max_tokens=4,
            timeout_s=5.0,
        )
        samples = [
            DatasetSample(sample_id=f"s{i}", prompt=f"prompt {i}", char_len=8, bucket="short")
            for i in range(4)
        ]

        out_dir = tmp_path / "ladder"
        manifest = await run_concurrency_ladder(
            scenario,
            "4, 1, 2",
            out_dir,
            target_url=base_url,
            api_key=secret,
            samples=samples,
            temperature=0.0,
            cache_prompt=False,
        )

        assert scenario.max_concurrency == 99
        assert manifest.concurrencies == [1, 2, 4]
        assert [step.concurrency for step in manifest.steps] == [1, 2, 4]
        assert manifest.provenance.source == "measured"
        assert all(flag is False for flag in seen_cache_prompts)
        assert secret not in json.dumps(manifest.to_dict())

        manifest_path = out_dir / "manifest.json"
        assert manifest_path.is_file()
        assert secret not in manifest_path.read_text(encoding="utf-8")

        loaded_manifest = load_ladder_manifest(manifest_path)
        assert loaded_manifest.concurrencies == [1, 2, 4]

        traces = load_ladder_traces(manifest_path)
        assert list(traces.keys()) == [1, 2, 4]
        for c in (1, 2, 4):
            trace_file = out_dir / "steps" / f"c{c}_trace.json"
            report_file = out_dir / "steps" / f"c{c}_report.json"
            assert trace_file.is_file()
            assert report_file.is_file()
            assert secret not in trace_file.read_text(encoding="utf-8")
            assert secret not in report_file.read_text(encoding="utf-8")
            assert traces[c].report.completed_requests == 4

        with pytest.raises(ValueError):
            await run_concurrency_ladder(scenario, "1,2", tmp_path / "neither")

        with pytest.raises(ValueError):
            await run_concurrency_ladder(
                scenario,
                "1,2",
                tmp_path / "both",
                target_url=base_url,
                llama_config=LlamaServerConfig(model_path=tmp_path / "missing.gguf"),
            )
    finally:
        await runner.cleanup()


@pytest.mark.v8_ladder
async def test_v8a_run_prefix_cache_ab_measures_speedup_and_cache_hit_rate(
    tmp_path: Path,
) -> None:
    secret = "sk-v8a-prefix-secret"

    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "qwen-v8"}]})

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        cache_prompt = bool(body.get("cache_prompt"))
        await asyncio.sleep(0.005 if cache_prompt else 0.045)
        cached_tokens = 192 if cache_prompt else 0
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        frames = [
            {"choices": [{"delta": {"content": "ok"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 256,
                    "completion_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            },
        ]
        for frame in frames:
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}?token={secret}"
        scenario = ScenarioConfig(
            name=f"v8a-ab-{secret}",
            model="qwen-v8",
            num_requests=4,
            max_concurrency=1,
            shared_prefix_ratio=1.0,
            max_tokens=4,
            timeout_s=5.0,
        )
        out_dir = tmp_path / "prefix_ab"
        ab = await run_prefix_cache_ab(
            scenario,
            out_dir,
            target_url=base_url,
            api_key=secret,
            temperature=0.0,
        )

        assert (out_dir / "cold_trace.json").is_file()
        assert (out_dir / "warm_trace.json").is_file()
        assert (out_dir / "prefix_cache_ab.json").is_file()
        assert ab.cold_ttft_p50_ms is not None and ab.warm_ttft_p50_ms is not None
        assert ab.cold_ttft_p50_ms > ab.warm_ttft_p50_ms
        assert ab.ttft_p50_speedup is not None and ab.ttft_p50_speedup > 1.5
        assert ab.ttft_p50_reduction_pct is not None and ab.ttft_p50_reduction_pct > 30.0
        assert ab.warm_cached_tokens_total == 4 * 192
        assert ab.warm_prompt_tokens_total == 4 * 256
        assert ab.warm_cache_hit_rate == pytest.approx(0.75)
        for artifact in ("cold_trace.json", "warm_trace.json", "prefix_cache_ab.json"):
            assert secret not in (out_dir / artifact).read_text(encoding="utf-8")
    finally:
        await runner.cleanup()


# --------------------------------------------------------------------------- V8B (Codex CLI)


@pytest.mark.v8_calibrator
def test_v8b_split_fit_holdout_and_score_invariants() -> None:
    assert split_fit_holdout_concurrencies([16, 1, 8, 2, 4]) == ([1, 4, 16], [2, 8])
    assert split_fit_holdout_concurrencies([4, 1, 2]) == ([1, 2, 4], [])
    assert split_fit_holdout_concurrencies([1, 2, 4, 8], holdout_concurrencies=[4]) == (
        [1, 2, 8],
        [4],
    )

    for bad_holdout in ([32], [1, 2, 4], [2, 2], [0], [True]):
        with pytest.raises(ValueError):
            split_fit_holdout_concurrencies(
                [1, 2, 4],
                holdout_concurrencies=bad_holdout,  # type: ignore[arg-type]
            )

    parity = ParityReport(
        schema_version="1.0",
        kind="ladder",
        title="score-check",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model="qwen"),
        passed=True,
        steps=[
            ParityStepComparison(
                concurrency=1,
                measured_rps=4.0,
                measured_tok_s=200.0,
                measured_ttft_p50_ms=20.0,
                measured_ttft_p95_ms=25.0,
                measured_tpot_p50_ms=4.0,
                measured_e2e_p95_ms=300.0,
                deltas=[
                    ParityMetricDelta("output_tokens_per_sec", 200.0, 220.0, 20.0, 10.0),
                    ParityMetricDelta("ttft_p95_ms", 25.0, 20.0, -5.0, -20.0),
                ],
            ),
            ParityStepComparison(
                concurrency=4,
                measured_rps=8.0,
                measured_tok_s=400.0,
                measured_ttft_p50_ms=80.0,
                measured_ttft_p95_ms=100.0,
                measured_tpot_p50_ms=8.0,
                measured_e2e_p95_ms=500.0,
                deltas=[
                    ParityMetricDelta("output_tokens_per_sec", 400.0, 420.0, 20.0, 5.0),
                    ParityMetricDelta("ttft_p95_ms", 100.0, 105.0, 5.0, 5.0),
                ],
            ),
        ],
    )
    score = score_parity_report(
        parity,
        concurrencies=[1, 4],
        objective_metrics=("output_tokens_per_sec", "ttft_p95_ms"),
    )
    assert score.fit_mape_pct == pytest.approx(10.0)
    assert score.max_abs_err_pct == pytest.approx(20.0)

    with pytest.raises(ValueError):
        score_parity_report(
            parity,
            concurrencies=[1],
            objective_metrics=("output_tokens_per_sec", "e2e_p95_ms"),
        )


@pytest.mark.v8_calibrator
def test_v8b_calibrate_cost_model_converges_without_holdout_leakage(tmp_path: Path) -> None:
    secret = "sk-v8b-calibrator-secret"
    truth_cost = {
        "stepOverheadMs": 1.83,
        "prefillBaseMs": 6.0,
        "prefillMsPerToken": 0.1217,
        "decodeBaseMs": 5.0,
        "decodeMsPerRequest": 0.9,
        "decodeFlopsPerRequest": 716_000_000.0,
        "decodeFlopsPerSecond": 400_000_000_000.0,
    }
    base_cost = {
        "stepOverheadMs": 1.83,
        "prefillBaseMs": 2.17,
        "prefillMsPerToken": 0.1217,
        "decodeBaseMs": 2.67,
        "decodeMsPerRequest": 0.086,
        "decodeFlopsPerRequest": 716_000_000.0,
        "decodeFlopsPerSecond": 1_000_000_000_000.0,
    }

    traces = {
        c: _synthetic_trace(c, truth_cost, secret=secret)
        for c in (1, 2, 4, 8, 16)
    }

    log_path = tmp_path / "replay_invocations.jsonl"
    replay_script = tmp_path / "fake_replay.py"
    _write_fake_calibrator_replay(replay_script, log_path)

    report = calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        base_profile="measured-m5-q4-0.5b",
        base_cost=base_cost,
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        tunable_params=(
            "decodeFlopsPerSecond",
            "decodeMsPerRequest",
            "decodeBaseMs",
            "prefillBaseMs",
        ),
        max_evaluations=50,
        rules=ParityRules(
            max_throughput_err_pct=15.0,
            max_ttft_p95_err_pct=15.0,
            max_tpot_p50_err_pct=15.0,
            max_e2e_p95_err_pct=15.0,
        ),
        title=f"V8 Calibration {secret}",
        replay_cmd=[sys.executable, str(replay_script)],
    )

    assert report.fit_concurrencies == [1, 4, 16]
    assert report.holdout_concurrencies == [2, 8]
    assert report.measured_source == "measured"
    assert report.simulated_source == "llm_server"
    assert report.before_parity.cost_model_version.startswith("measured-m5-q4-0.5b")
    assert report.after_parity.cost_model_version == "measured-m5-q4-0.5b+override"
    assert report.after_score.fit_mape_pct < report.before_score.fit_mape_pct
    assert report.after_score.fit_mape_pct < 5.0
    assert report.after_score.holdout_mape_pct is not None
    assert report.before_score.holdout_mape_pct is not None
    assert report.after_score.holdout_mape_pct < report.before_score.holdout_mape_pct
    assert report.after_score.holdout_mape_pct < 5.0
    assert report.passed is True
    assert "measured-m5-q4-0.5b-v2" in report.ts_profile_snippet
    assert "provenance" in report.ts_profile_snippet

    # Verify zero holdout leakage: intermediate optimization steps must NEVER invoke c=2 or c=8.
    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(invocations) > 10
    intermediate = invocations[5:-5]
    assert intermediate, "expected intermediate fit-set optimization calls"
    assert {item["concurrency"] for item in intermediate}.issubset({1, 4, 16})

    cal_json, cal_md = write_calibration_artifacts(report, tmp_path / "cal_out", api_key=secret)
    assert cal_json.is_file() and cal_md.is_file()
    assert secret not in cal_json.read_text(encoding="utf-8")
    assert secret not in cal_md.read_text(encoding="utf-8")
    assert secret not in render_calibration_markdown(report, api_key=secret)
    loaded = CalibrationReport.from_dict(json.loads(cal_json.read_text(encoding="utf-8")))
    assert loaded.calibrated_profile_id == "measured-m5-q4-0.5b-v2"

    with pytest.raises(ValueError):
        calibrate_cost_model(
            traces,
            llm_server_dir=tmp_path,
            base_cost={**base_cost, "unknownField": 1.0},
            replay_cmd=[sys.executable, str(replay_script)],
        )
    with pytest.raises(ValueError):
        calibrate_cost_model(
            traces,
            llm_server_dir=tmp_path,
            base_cost={**base_cost, "decodeBaseMs": -1.0},
            replay_cmd=[sys.executable, str(replay_script)],
        )
    with pytest.raises(ValueError):
        calibrate_cost_model(
            traces,
            llm_server_dir=tmp_path,
            base_cost={**base_cost, "decodeFlopsPerSecond": math.nan},
            replay_cmd=[sys.executable, str(replay_script)],
        )


@pytest.mark.v8_calibrator
def test_v8b_calibration_audit_script_passes_and_writes_json(tmp_path: Path) -> None:
    json_out = tmp_path / "v8_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/v8_calibration_audit.py",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    names = {item["name"] for item in data["checks"]}
    assert {
        "invalid_cost_bounds_fail_closed",
        "holdout_isolation_no_leakage",
        "simulated_label_and_monotonic_fit_invariants",
        "secret_redaction_audit",
    }.issubset(names)


# --------------------------------------------------------------------------- V8C (pi)


@pytest.mark.v8_dashboard
def test_v8c_detect_load_and_render_calibration_dashboard_offline_and_safe(
    tmp_path: Path,
) -> None:
    secret = "sk-v8c-dashboard-secret"
    xss = "<script>alert(1)</script>"
    truth_cost = {
        "stepOverheadMs": 1.83,
        "prefillBaseMs": 6.0,
        "prefillMsPerToken": 0.1217,
        "decodeBaseMs": 5.0,
        "decodeMsPerRequest": 0.9,
        "decodeFlopsPerRequest": 716_000_000.0,
        "decodeFlopsPerSecond": 400_000_000_000.0,
    }
    base_cost = {
        "stepOverheadMs": 1.83,
        "prefillBaseMs": 2.17,
        "prefillMsPerToken": 0.1217,
        "decodeBaseMs": 2.67,
        "decodeMsPerRequest": 0.086,
        "decodeFlopsPerRequest": 716_000_000.0,
        "decodeFlopsPerSecond": 1_000_000_000_000.0,
    }
    traces = {c: _synthetic_trace(c, truth_cost, secret=secret) for c in (1, 2, 4, 8, 16)}
    log_path = tmp_path / "replay_invocations.jsonl"
    replay_script = tmp_path / "fake_replay.py"
    _write_fake_calibrator_replay(replay_script, log_path)

    # Build a representative CalibrationReport directly so V8C tests stay independent of V8B.
    steps_before = []
    steps_after = []
    for c in (1, 2, 4, 8, 16):
        m = _ground_truth_metrics(c, truth_cost)
        b = _ground_truth_metrics(c, base_cost)
        steps_before.append((c, traces[c], m, b))
        steps_after.append((c, traces[c], m, m))

    before_parity = build_ladder_parity_report(
        {c: t for c, t, _, _ in steps_before},
        {
            c: {
                "continuous-batching": SimSummarySnapshot(
                    strategy="continuous-batching",
                    simulated=True,
                    cost_model_version="measured-m5-q4-0.5b",
                    total_requests=4,
                    completed_requests=4,
                    makespan_ms=b["makespan_ms"],
                    rps=4.0 / (b["makespan_ms"] / 1000.0),
                    output_tokens_per_sec=b["tok_s"],
                    ttft_p50_ms=b["ttft_p50"],
                    ttft_p95_ms=b["ttft_p95"],
                    tpot_p50_ms=b["tpot_p50"],
                    tpot_p95_ms=b["tpot_p50"] * 1.1,
                    e2e_p95_ms=b["e2e_p95"],
                )
            }
            for c, _, _, b in steps_before
        },
        title=f"Before {xss} {secret}",
    )
    after_parity = build_ladder_parity_report(
        {c: t for c, t, _, _ in steps_after},
        {
            c: {
                "continuous-batching": SimSummarySnapshot(
                    strategy="continuous-batching",
                    simulated=True,
                    cost_model_version="measured-m5-q4-0.5b+override",
                    total_requests=4,
                    completed_requests=4,
                    makespan_ms=a["makespan_ms"],
                    rps=4.0 / (a["makespan_ms"] / 1000.0),
                    output_tokens_per_sec=a["tok_s"],
                    ttft_p50_ms=a["ttft_p50"],
                    ttft_p95_ms=a["ttft_p95"],
                    tpot_p50_ms=a["tpot_p50"],
                    tpot_p95_ms=a["tpot_p50"] * 1.1,
                    e2e_p95_ms=a["e2e_p95"],
                )
            }
            for c, _, _, a in steps_after
        },
        title=f"After {xss} {secret}",
    )
    # Construct CalibrationReport cleanly via schemas.
    from infer_bench.schemas import CalibrationMetricScore, CalibrationParamChange

    report = CalibrationReport(
        schema_version="1.0",
        title=f"V8 Calibration {xss} {secret}",
        base_profile="measured-m5-q4-0.5b",
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        measured_source="measured",
        simulated_source="llm_server",
        provenance=TraceProvenance(model=f"qwen2.5-0.5b-{xss}-{secret}", model_sha256="b" * 64),
        fit_concurrencies=[1, 4, 16],
        holdout_concurrencies=[2, 8],
        objective_metrics=["output_tokens_per_sec", "ttft_p95_ms", "tpot_p50_ms", "e2e_p95_ms"],
        evaluations=24,
        passed=True,
        rules=ParityRules(max_throughput_err_pct=15.0),
        before_score=CalibrationMetricScore(
            fit_mape_pct=62.5, holdout_mape_pct=58.0, max_abs_err_pct=140.0
        ),
        after_score=CalibrationMetricScore(
            fit_mape_pct=2.1, holdout_mape_pct=3.4, max_abs_err_pct=6.5
        ),
        base_cost=base_cost,
        calibrated_cost=truth_cost,
        param_changes=[
            CalibrationParamChange(
                name="decodeFlopsPerSecond",
                before=1_000_000_000_000.0,
                after=400_000_000_000.0,
                rel_change_pct=-60.0,
            ),
            CalibrationParamChange(
                name="decodeMsPerRequest",
                before=0.086,
                after=0.9,
                rel_change_pct=946.51,
            ),
        ],
        before_parity=before_parity,
        after_parity=after_parity,
        ts_profile_snippet="id: 'measured-m5-q4-0.5b-v2',\n// snippet",
        failures=[f"sample note {xss} {secret}"],
        notes=[f"note {secret}"],
    )

    payload = report.to_dict()
    assert detect_calibration_report(payload) is True
    assert detect_calibration_report(before_parity.to_dict()) is False
    assert detect_calibration_report(traces[1].report.to_dict()) is False
    assert detect_calibration_report({}) is False

    in_path = tmp_path / "calibration.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_calibration_report(in_path)
    assert loaded.calibrated_profile_id == "measured-m5-q4-0.5b-v2"

    html_doc = render_calibration_html(report, title=f"Dashboard {xss} {secret}", api_key=secret)
    assert html_doc.lstrip().startswith("<!DOCTYPE html>")
    assert "<style>" in html_doc
    assert "<svg" in html_doc
    assert not re.search(r"<script[^>]+src=", html_doc, re.IGNORECASE)
    assert not re.search(r"<link[^>]+href=[\"']https?://", html_doc, re.IGNORECASE)
    assert "@import url(http" not in html_doc.lower()
    assert "MEASURED" in html_doc
    assert "SIMULATED" in html_doc
    assert "Before" in html_doc
    assert "After" in html_doc
    assert "Fit" in html_doc
    assert "Holdout" in html_doc
    assert "decodeFlopsPerSecond" in html_doc
    assert "measured-m5-q4-0.5b-v2" in html_doc
    assert "<script>alert(1)" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert secret not in html_doc

    out_html = tmp_path / "nested" / "calibration.html"
    written = write_calibration_html(in_path, out_html, api_key=secret)
    assert written == out_html
    assert out_html.is_file()
    assert secret not in out_html.read_text(encoding="utf-8")
