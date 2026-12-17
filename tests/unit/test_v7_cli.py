"""CLI integration tests for V7 subcommands (`probe`, real `run`, `parity`, `report` routing)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench import cli
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    RequestTraceRecord,
    SimSummarySnapshot,
    TraceProvenance,
)


async def _start_fake_real_server() -> tuple[web.AppRunner, str]:
    async def handle_models(request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != "Bearer sk-v7-cli-secret":
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.json_response({"object": "list", "data": [{"id": "qwen-test"}]})

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def handle_slots(_request: web.Request) -> web.Response:
        return web.json_response([{"id": 0, "is_processing": False}])

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        frames = [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 96,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 32},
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
    app.router.add_get("/health", handle_health)
    app.router.add_get("/slots", handle_slots)
    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


def _write_sample_trace(path: Path, *, duration_s: float = 2.0, tok_s: float = 400.0) -> None:
    stats = LatencyStats(count=2, mean=100.0, p50=100.0, p95=120.0, p99=120.0, min=80.0, max=120.0)
    trace = BenchmarkTrace(
        schema_version="1.0",
        scenario="v7-cli-trace",
        target_url="http://127.0.0.1:8099",
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            model="qwen-test",
            model_sha256="a" * 64,
        ),
        report=BenchmarkReport(
            scenario="v7-cli-trace",
            target_url="http://127.0.0.1:8099",
            total_requests=2,
            completed_requests=2,
            failed_requests=0,
            error_rate=0.0,
            duration_s=duration_s,
            rps=2.0 / duration_s,
            output_tokens_per_sec=tok_s,
            ttft_ms=stats,
            itl_ms=stats,
            e2e_ms=stats,
        ),
        requests=[
            RequestTraceRecord(
                request_id="r0",
                arrival_offset_ms=0.0,
                ok=True,
                prompt_tokens=128,
                output_tokens=32,
                ttft_ms=90.0,
                first_content_ms=95.0,
                tpot_ms=10.0,
                itl_ms=[10.0],
                e2e_ms=400.0,
                reasoning_chunks=1,
                content_chunks=2,
            ),
            RequestTraceRecord(
                request_id="r1",
                arrival_offset_ms=5.0,
                ok=True,
                prompt_tokens=128,
                output_tokens=32,
                ttft_ms=110.0,
                first_content_ms=115.0,
                tpot_ms=12.0,
                itl_ms=[12.0],
                e2e_ms=480.0,
                reasoning_chunks=1,
                content_chunks=2,
            ),
        ],
    )
    path.write_text(json.dumps(trace.to_dict()), encoding="utf-8")


def test_cli_probe_and_real_run_with_dataset_and_trace(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import asyncio

    secret = "sk-v7-cli-secret"

    async def _setup() -> tuple[web.AppRunner, str]:
        return await _start_fake_real_server()

    loop = asyncio.new_event_loop()
    runner, base_url = loop.run_until_complete(_setup())
    try:
        # Run CLI synchronously from a background thread so asyncio.run inside CLI has its own loop.
        from concurrent.futures import ThreadPoolExecutor

        def _invoke(argv: list[str]) -> int:
            return cli.main(argv)

        with ThreadPoolExecutor(max_workers=1) as pool:
            # 1. probe --json
            code = loop.run_in_executor(
                pool,
                _invoke,
                ["probe", "--target", f"{base_url}/v1", "--api-key", secret, "--json"],
            )
            exit_code = loop.run_until_complete(code)
            captured = capsys.readouterr()
            assert exit_code == 0
            assert secret not in captured.out
            info = json.loads(captured.out)
            assert info["runtime"] == "llama-server"
            assert info["models"] == ["qwen-test"]
            assert info["slots_total"] == 1

            # 2. run --dataset --trace-out
            scenario_path = tmp_path / "scen.yaml"
            scenario_path.write_text(
                "\n".join(
                    [
                        "name: cli-real-run",
                        "model: qwen-test",
                        "num_requests: 2",
                        "max_concurrency: 2",
                        "max_tokens: 16",
                        "timeout_s: 5.0",
                        "include_usage: true",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            dataset_path = tmp_path / "prompts.jsonl"
            dataset_path.write_text(
                json.dumps({"id": "p1", "prompt": "Hello real model."}) + "\n",
                encoding="utf-8",
            )
            out_report = tmp_path / "report.json"
            out_trace = tmp_path / "trace.json"

            code2 = loop.run_in_executor(
                pool,
                _invoke,
                [
                    "run",
                    "--scenario",
                    str(scenario_path),
                    "--target",
                    f"{base_url}/v1",
                    "--out",
                    str(out_report),
                    "--api-key",
                    secret,
                    "--dataset",
                    str(dataset_path),
                    "--trace-out",
                    str(out_trace),
                    "--temperature",
                    "0.0",
                    "--no-cache-prompt",
                ],
            )
            exit_code2 = loop.run_until_complete(code2)
            captured2 = capsys.readouterr()
            assert exit_code2 == 0
            assert secret not in captured2.out
            assert out_report.is_file() and out_trace.is_file()
            trace_data = json.loads(out_trace.read_text(encoding="utf-8"))
            assert trace_data["provenance"]["source"] == "measured"
            assert trace_data["report"]["completed_requests"] == 2
            assert trace_data["requests"][0]["prompt_tokens"] == 96
            assert trace_data["requests"][0]["reasoning_chunks"] == 1

            # 3. Real-target flag combined with --engine rust fails closed with code 1.
            code3 = cli.main(
                [
                    "run",
                    "--scenario",
                    str(scenario_path),
                    "--target",
                    base_url,
                    "--out",
                    str(tmp_path / "r2.json"),
                    "--engine",
                    "rust",
                    "--trace-out",
                    str(tmp_path / "t2.json"),
                ]
            )
            err3 = capsys.readouterr().err
            assert code3 == 1
            assert "require --engine python" in err3
    finally:
        loop.run_until_complete(runner.cleanup())
        loop.close()


def test_cli_parity_and_report_auto_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v7-parity-cli-secret"
    trace_path = tmp_path / "trace.json"
    _write_sample_trace(trace_path, duration_s=2.0, tok_s=400.0)

    def _fake_replay(*_args: Any, **_kwargs: Any) -> dict[str, SimSummarySnapshot]:
        return {
            "continuous-batching": SimSummarySnapshot(
                strategy="continuous-batching",
                simulated=True,
                cost_model_version="measured-m5-q4-0.5b",
                total_requests=2,
                completed_requests=2,
                makespan_ms=1800.0,
                rps=1.11,
                output_tokens_per_sec=440.0,
                ttft_p50_ms=105.0,
                ttft_p95_ms=125.0,
                tpot_p50_ms=11.0,
                tpot_p95_ms=12.0,
                e2e_p95_ms=115.0,
            ),
            "fcfs": SimSummarySnapshot(
                strategy="fcfs",
                simulated=True,
                cost_model_version="measured-m5-q4-0.5b",
                total_requests=2,
                completed_requests=2,
                makespan_ms=3600.0,
                rps=0.55,
                output_tokens_per_sec=220.0,
                ttft_p50_ms=220.0,
                ttft_p95_ms=300.0,
                tpot_p50_ms=9.0,
                tpot_p95_ms=9.0,
                e2e_p95_ms=320.0,
            ),
        }

    monkeypatch.setattr(cli, "run_llm_server_replay", _fake_replay)

    out_dir = tmp_path / "parity-out"
    html_out = tmp_path / "parity-out" / "parity.html"
    code_pass = cli.main(
        [
            "parity",
            "--trace",
            str(trace_path),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--html-out",
            str(html_out),
            "--max-makespan-err-pct",
            "15",
            "--api-key",
            secret,
        ]
    )
    out_pass = capsys.readouterr().out
    assert code_pass == 0
    assert (out_dir / "parity.json").is_file()
    assert (out_dir / "parity.md").is_file()
    assert html_out.is_file()
    assert secret not in out_pass

    # Failing parity threshold must exit 2.
    code_fail = cli.main(
        [
            "parity",
            "--trace",
            str(trace_path),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "parity-fail"),
            "--max-makespan-err-pct",
            "2",
        ]
    )
    capsys.readouterr()
    assert code_fail == 2

    # `infer-bench report` auto-routes ParityReport JSON + --trace to parity_dashboard.
    routed_html = tmp_path / "routed.html"
    code_rep = cli.main(
        [
            "report",
            "--input",
            str(out_dir / "parity.json"),
            "--trace",
            str(trace_path),
            "--out",
            str(routed_html),
        ]
    )
    capsys.readouterr()
    assert code_rep == 0
    html_text = routed_html.read_text(encoding="utf-8")
    assert "MEASURED" in html_text.upper() and "SIMULATED" in html_text.upper()
    assert "reasoning" in html_text.lower()

    # Passing --trace with a non-parity BenchmarkReport fails closed with exit 1.
    non_parity = tmp_path / "non_parity.json"
    non_parity.write_text(
        json.dumps(
            ParityReport(
                schema_version="1.0",
                kind="single",
                title="unused",
                measured_source="measured",
                simulated_source="llm_server",
                cost_model_version="measured-m5-q4-0.5b",
                provenance=TraceProvenance(),
                passed=True,
                deltas=[ParityMetricDelta("makespan_ms", 1.0, 1.0, 0.0, 0.0)],
            ).to_dict()
        ),
        encoding="utf-8",
    )
    assert sys.executable  # sanity
    bad_trace_code = cli.main(
        [
            "report",
            "--input",
            str(trace_path),  # BenchmarkTrace is not a ParityReport
            "--trace",
            str(trace_path),
            "--out",
            str(tmp_path / "bad.html"),
        ]
    )
    err_bad = capsys.readouterr().err
    assert bad_trace_code == 1
    assert "Traceback" not in err_bad


async def test_real_target_disambiguates_cycled_sample_ids_and_paces_arrival_offsets() -> None:
    """Regression: cycled DatasetSample IDs stay unique and arrival_offset_ms reflects send time."""
    import asyncio

    from infer_bench.real_target import run_real_benchmark
    from infer_bench.schemas import DatasetSample, ScenarioConfig
    from infer_bench.sim_bridge import trace_to_sim_requests

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await asyncio.sleep(0.04)
        for frame in (
            {"choices": [{"delta": {"content": "a"}}]},
            {"choices": [{"delta": {"content": "b"}}]},
            {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 2}},
        ):
            await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}"
        cycled = [
            DatasetSample(sample_id="dup", prompt="hello 1", char_len=7, bucket="short"),
            DatasetSample(sample_id="dup", prompt="hello 2", char_len=7, bucket="short"),
            DatasetSample(sample_id="dup", prompt="hello 3", char_len=7, bucket="short"),
        ]
        scenario = ScenarioConfig(
            name="v7-disambig-and-pace",
            model="test-model",
            num_requests=3,
            max_concurrency=1,
            max_tokens=8,
            timeout_s=5.0,
            include_usage=True,
        )
        trace = await run_real_benchmark(scenario, base_url, samples=cycled)
        assert [r.request_id for r in trace.requests] == ["dup", "dup#2", "dup#3"]
        # Under max_concurrency=1 with 40ms per request, arrival offsets must reflect actual send.
        offsets = [r.arrival_offset_ms for r in trace.requests]
        assert offsets[1] - offsets[0] >= 30.0
        assert offsets[2] - offsets[1] >= 30.0
        # Seam check: trace_to_sim_requests accepts cycled trace without duplicate ID failure.
        sim_reqs = trace_to_sim_requests(trace)
        assert [item["id"] for item in sim_reqs] == ["dup", "dup#2", "dup#3"]
    finally:
        await runner.cleanup()


def test_cli_ci_gate_parity_pass_fail_and_redaction(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v7-cigate-secret"
    passing_path = tmp_path / "parity-pass.json"
    passing_report = ParityReport(
        schema_version="1.0",
        kind="single",
        title="cli-parity-pass",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model="qwen-test"),
        passed=True,
        deltas=[ParityMetricDelta("makespan_ms", 100.0, 102.0, 2.0, 2.0)],
    )
    passing_path.write_text(json.dumps(passing_report.to_dict()), encoding="utf-8")

    code_pass = cli.main(["ci-gate", "--input", str(passing_path), "--json"])
    out_pass = capsys.readouterr().out
    assert code_pass == 0
    summary = json.loads(out_pass)
    assert summary["kind"] == "parity"
    assert summary["passed"] is True
    assert summary["total_checks"] == 1
    assert summary["failed_checks"] == 0

    failing_path = tmp_path / "parity-fail.json"
    failing_report = ParityReport(
        schema_version="1.0",
        kind="single",
        title=f"cli-parity-{secret}",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model="qwen-test"),
        passed=False,
        deltas=[ParityMetricDelta("ttft_p95_ms", 10.0, 20.0, 10.0, 100.0)],
        failures=[f"ttft_p95_ms: relative error 100.000% exceeds limit ±15% {secret}"],
    )
    failing_path.write_text(json.dumps(failing_report.to_dict()), encoding="utf-8")
    junit_out = tmp_path / "parity-junit.xml"
    md_out = tmp_path / "parity-summary.md"

    code_fail = cli.main(
        [
            "ci-gate",
            "--input",
            str(failing_path),
            "--junit-out",
            str(junit_out),
            "--markdown-out",
            str(md_out),
            "--api-key",
            secret,
        ]
    )
    captured = capsys.readouterr()
    assert code_fail == 2
    assert secret not in captured.out
    assert "**Status:** FAIL" in captured.out
    assert "## Deltas" in captured.out
    assert secret not in junit_out.read_text(encoding="utf-8")
    assert secret not in md_out.read_text(encoding="utf-8")
