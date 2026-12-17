"""Unit and adversarial tests for the V7B llm_server bridge."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from infer_bench.metrics import compute_latency_stats
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    LatencyStats,
    ParityReport,
    ParityRules,
    RequestTraceRecord,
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

pytestmark = pytest.mark.v7_sim_bridge

REAL_LLM_SERVER_DIR = Path("/Users/yunni/Projects/llm_server")
REAL_REPLAY_TS = REAL_LLM_SERVER_DIR / "src" / "cli" / "replay.ts"

_METRIC_ORDER = [
    "makespan_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "e2e_p95_ms",
    "output_tokens_per_sec",
]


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
    scenario: str = "unit-burst",
    duration_s: float = 4.0,
    tok_s: float = 500.0,
    ttft_p50: float = 100.0,
    ttft_p95: float = 200.0,
    tpot_values: tuple[float, ...] = (10.0, 10.0, 12.0, 12.0),
    e2e_p95: float = 1000.0,
    secret: str = "",
) -> BenchmarkTrace:
    target_url = f"http://127.0.0.1:8099?token={secret}" if secret else "http://127.0.0.1:8099"
    requests = [
        RequestTraceRecord(
            request_id=f"r{index:02d}",
            arrival_offset_ms=float(index * 15),
            ok=True,
            prompt_tokens=256,
            output_tokens=64,
            cached_tokens=128 if index > 0 else 0,
            ttft_ms=ttft_p50 if index < 2 else ttft_p95,
            first_content_ms=(ttft_p50 if index < 2 else ttft_p95) + 12.0,
            tpot_ms=tpot_values[index % len(tpot_values)],
            itl_ms=[99.0, 99.0, 99.0],
            e2e_ms=e2e_p95,
            reasoning_chunks=2,
            content_chunks=6,
            prefix_group="shared" if index > 0 else "unique",
            prefix_tokens=128 if index > 0 else None,
        )
        for index in range(4)
    ]
    report = BenchmarkReport(
        scenario=scenario,
        target_url=target_url,
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=0.0,
        duration_s=duration_s,
        rps=4.0 / duration_s if duration_s > 0 else 0.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p50, ttft_p95),
        itl_ms=_stats(8.0, 12.0),
        e2e_ms=_stats(800.0, e2e_p95),
        errors={},
    )
    model = f"unit-model-{secret}" if secret else "qwen2.5-0.5b-instruct-q4_k_m"
    server_args: dict[str, Any] = {"parallel": 8, "ctx_size": 16384}
    if secret:
        server_args["api_key"] = secret
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=scenario,
        target_url=target_url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            runtime_version="1.1.1",
            model=model,
            model_sha256="deadbeef" * 8,
            server_args=server_args,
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
    ttft_p50: float | None = 110.0,
    ttft_p95: float | None = 210.0,
    tpot_p50: float | None = 10.0,
    e2e_p95: float | None = 950.0,
    simulated: bool = True,
    cost_model_version: str = "measured-m5-q4-0.5b",
) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy=strategy,
        simulated=simulated,
        cost_model_version=cost_model_version,
        total_requests=4,
        completed_requests=4,
        makespan_ms=makespan_ms,
        rps=4000.0 / makespan_ms,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=None if tpot_p50 is None else tpot_p50 * 1.2,
        e2e_p95_ms=e2e_p95,
        avg_decode_batch_size=3.2,
        prefix_token_hit_rate=0.375,
        kv_peak_physical_blocks=128,
    )


_FAKE_REPLAY_SCRIPT = r"""
import json
import math
import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
capture_path = sys.argv[2] if len(sys.argv) > 2 else ""
payload_text = sys.stdin.read()
payload = json.loads(payload_text)
if capture_path:
    with open(capture_path, "w", encoding="utf-8") as handle:
        handle.write(payload_text)

if mode == "nonzero":
    print("replay failed intentionally", file=sys.stderr)
    raise SystemExit(3)
if mode == "timeout":
    time.sleep(1.5)
    raise SystemExit(0)
if mode == "bad_json":
    print("not-json")
    raise SystemExit(0)

def make_summary(strategy, tok_s):
    return {
        "strategy": strategy,
        "simulated": True,
        "totalRequests": len(payload["requests"]),
        "completedRequests": len(payload["requests"]),
        "makespanMs": 3600.0,
        "throughputRequestsPerSecond": 1.111,
        "throughputOutputTokensPerSecond": tok_s,
        "ttftMs": {"p50": 110.0, "p95": 210.0},
        "tpotMs": {"p50": 10.0, "p95": 12.0},
        "e2eMs": {"p95": 950.0},
        "avgDecodeBatchSize": 3.2,
        "prefixCache": {"tokenHitRate": 0.375},
        "kvPeakPhysicalBlocks": 128,
    }

if mode == "minimal":
    summary = {
        "strategy": "continuous-batching",
        "simulated": True,
        "totalRequests": 4,
        "completedRequests": 4,
        "makespanMs": 100.0,
        "throughputRequestsPerSecond": 2.0,
        "throughputOutputTokensPerSecond": 50.0,
    }
    output = {
        "simulated": True,
        "costModelVersion": "minimal-cost",
        "runs": [{"strategy": "continuous-batching", "summary": summary}],
    }
    print(json.dumps(output))
    raise SystemExit(0)

strategies = payload.get("schedulers") or ["continuous-batching", "fcfs"]
runs = []
for strategy in strategies:
    runs.append({
        "strategy": strategy,
        "summary": make_summary(strategy, 550.0 if strategy == "continuous-batching" else 220.0),
    })

top_simulated = mode != "top_false"
cost_model = "cost-model-audit"
if mode == "empty_cost":
    cost_model = ""
if mode == "missing_cost":
    cost_model = None
if mode == "summary_false":
    runs[0]["summary"]["simulated"] = False
if mode == "missing_runs":
    runs = []
if mode == "bad_summary":
    del runs[0]["summary"]["makespanMs"]
if mode == "noninteger_total":
    runs[0]["summary"]["totalRequests"] = 4.5
if mode == "nan_makespan":
    runs[0]["summary"]["makespanMs"] = math.nan
if mode == "dup_strategy":
    runs.append({
        "strategy": runs[0]["strategy"],
        "summary": make_summary(runs[0]["strategy"], 550.0),
    })
if mode == "summary_mismatch":
    runs[0]["summary"]["strategy"] = "unsupported"

output = {
    "schemaVersion": "1.0",
    "simulated": top_simulated,
    "runs": runs,
}
if cost_model is not None:
    output["costModelVersion"] = cost_model
print(json.dumps(output))
""".strip()


def _write_fake_replay(tmp_path: Path) -> Path:
    path = tmp_path / "fake_replay.py"
    path.write_text(_FAKE_REPLAY_SCRIPT + "\n", encoding="utf-8")
    return path


def _base_request() -> dict[str, Any]:
    return {
        "id": "r00",
        "arrivalTime": 0.0,
        "promptTokens": 256,
        "maxNewTokens": 64,
        "prefix": {"key": "shared", "tokens": 128},
    }


def _invoke_fake_replay(
    tmp_path: Path,
    mode: str = "ok",
    *,
    capture: Path | None = None,
    requests: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, SimSummarySnapshot]:
    script = _write_fake_replay(tmp_path)
    command = [sys.executable, str(script), mode]
    if capture is not None:
        command.append(str(capture))
    return run_llm_server_replay(
        requests if requests is not None else [_base_request()],
        llm_server_dir=tmp_path,
        replay_cmd=command,
        **kwargs,
    )


def test_trace_to_sim_requests_maps_successes_and_prefix_fallbacks() -> None:
    trace = _sample_trace()
    trace.requests[1].prefix_tokens = None
    trace.requests.append(
        RequestTraceRecord(
            request_id="failed-record",
            arrival_offset_ms=10.0,
            ok=False,
            prompt_tokens=None,
            output_tokens=0,
        )
    )

    converted = trace_to_sim_requests(trace, default_prefix_tokens=64)
    assert [item["id"] for item in converted] == ["r00", "r01", "r02", "r03"]
    assert converted[0] == {
        "id": "r00",
        "arrivalTime": 0.0,
        "promptTokens": 256,
        "maxNewTokens": 64,
    }
    assert converted[1]["prefix"] == {"key": "shared", "tokens": 64}
    assert converted[2]["prefix"] == {"key": "shared", "tokens": 128}
    assert converted[3]["prefix"] == {"key": "shared", "tokens": 128}
    assert converted[3]["arrivalTime"] == 45.0

    trace.requests[1].prefix_group = "unique"
    converted_non_shared = trace_to_sim_requests(trace, default_prefix_tokens=64)
    assert "prefix" not in converted_non_shared[1]

    trace.requests[1].prefix_group = ""
    trace.requests[1].prefix_tokens = 32
    converted_empty_group = trace_to_sim_requests(trace, default_prefix_tokens=64)
    assert "prefix" not in converted_empty_group[1]


def test_trace_to_sim_requests_fail_closed_on_invalid_fields() -> None:
    no_success = _sample_trace()
    for record in no_success.requests:
        record.ok = False
    with pytest.raises(ValueError):
        trace_to_sim_requests(no_success)

    for bad_id in ("", "   "):
        trace = _sample_trace()
        trace.requests[0].request_id = bad_id
        with pytest.raises(ValueError):
            trace_to_sim_requests(trace)

    trace = _sample_trace()
    trace.requests[1].request_id = trace.requests[0].request_id
    with pytest.raises(ValueError):
        trace_to_sim_requests(trace)

    for bad_arrival in (-0.1, math.nan, math.inf, True):
        trace = _sample_trace()
        trace.requests[0].arrival_offset_ms = bad_arrival  # type: ignore[assignment]
        with pytest.raises(ValueError):
            trace_to_sim_requests(trace)

    for bad_prompt in (None, 0, -1, True, 256.0, "256"):
        trace = _sample_trace()
        trace.requests[0].prompt_tokens = bad_prompt  # type: ignore[assignment]
        with pytest.raises(ValueError):
            trace_to_sim_requests(trace)

    for bad_output in (0, -1, True, 64.0, None):
        trace = _sample_trace()
        trace.requests[0].output_tokens = bad_output  # type: ignore[assignment]
        with pytest.raises(ValueError):
            trace_to_sim_requests(trace)

    for bad_prefix in (0, -1, 257, True, 128.0):
        trace = _sample_trace()
        trace.requests[1].prefix_tokens = bad_prefix  # type: ignore[assignment]
        with pytest.raises(ValueError):
            trace_to_sim_requests(trace)

    trace = _sample_trace()
    trace.requests[1].prefix_group = "   "
    with pytest.raises(ValueError):
        trace_to_sim_requests(trace)

    trace = _sample_trace()
    trace.requests[1].prefix_group = 123  # type: ignore[assignment]
    with pytest.raises(ValueError):
        trace_to_sim_requests(trace)

    trace = _sample_trace()
    trace.requests[1].prefix_tokens = None
    for bad_default in (0, -1, 257, True, 64.0):
        with pytest.raises(ValueError):
            trace_to_sim_requests(
                trace,
                default_prefix_tokens=bad_default,  # type: ignore[arg-type]
            )


def test_run_llm_server_replay_builds_exact_payload_and_maps_summaries(
    tmp_path: Path,
) -> None:
    capture = tmp_path / "payload.json"
    requests = [_base_request()]
    runs = _invoke_fake_replay(
        tmp_path,
        capture=capture,
        requests=requests,
        profile="custom-profile",
        max_batch_size=4,
        prefill_chunk_size=128,
        max_num_batched_tokens=1024,
        kv_blocks=256,
        block_size=8,
        schedulers=("continuous-batching",),
    )

    assert json.loads(capture.read_text(encoding="utf-8")) == {
        "profile": "custom-profile",
        "engine": {
            "maxBatchSize": 4,
            "prefillChunkSize": 128,
            "maxNumBatchedTokens": 1024,
            "kv": {"blockSize": 8, "totalBlocks": 256},
        },
        "schedulers": ["continuous-batching"],
        "requests": requests,
    }
    assert set(runs) == {"continuous-batching"}
    cb = runs["continuous-batching"]
    assert cb.strategy == "continuous-batching"
    assert cb.simulated is True
    assert cb.cost_model_version == "cost-model-audit"
    assert cb.total_requests == 1
    assert cb.completed_requests == 1
    assert cb.makespan_ms == pytest.approx(3600.0)
    assert cb.rps == pytest.approx(1.111)
    assert cb.output_tokens_per_sec == pytest.approx(550.0)
    assert cb.ttft_p50_ms == pytest.approx(110.0)
    assert cb.ttft_p95_ms == pytest.approx(210.0)
    assert cb.tpot_p50_ms == pytest.approx(10.0)
    assert cb.tpot_p95_ms == pytest.approx(12.0)
    assert cb.e2e_p95_ms == pytest.approx(950.0)
    assert cb.avg_decode_batch_size == pytest.approx(3.2)
    assert cb.prefix_token_hit_rate == pytest.approx(0.375)
    assert cb.kv_peak_physical_blocks == 128

    both_runs = _invoke_fake_replay(tmp_path, schedulers=("fcfs", "continuous-batching"))
    assert set(both_runs) == {"continuous-batching", "fcfs"}
    assert both_runs["fcfs"].output_tokens_per_sec == pytest.approx(220.0)

    minimal = _invoke_fake_replay(tmp_path, mode="minimal")
    cb_minimal = minimal["continuous-batching"]
    assert cb_minimal.cost_model_version == "minimal-cost"
    assert cb_minimal.ttft_p50_ms is None
    assert cb_minimal.ttft_p95_ms is None
    assert cb_minimal.tpot_p50_ms is None
    assert cb_minimal.tpot_p95_ms is None
    assert cb_minimal.e2e_p95_ms is None
    assert cb_minimal.avg_decode_batch_size == 0.0
    assert cb_minimal.prefix_token_hit_rate == 0.0
    assert cb_minimal.kv_peak_physical_blocks == 0


def test_run_llm_server_replay_default_tsx_command_captures_argv_cwd_and_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_dir = tmp_path / "llm_server"
    replay_ts = server_dir / "src" / "cli" / "replay.ts"
    replay_ts.parent.mkdir(parents=True)
    replay_ts.write_text("// dummy replay entrypoint\n", encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    node_path = fake_bin / "node"
    node_script = f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
Path(os.environ["FAKE_NODE_ARGS"]).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
Path(os.environ["FAKE_NODE_CWD"]).write_text(os.getcwd(), encoding="utf-8")
Path(os.environ["FAKE_NODE_STDIN"]).write_text(json.dumps(payload), encoding="utf-8")
summary = {{
    "strategy": "continuous-batching",
    "simulated": True,
    "totalRequests": len(payload["requests"]),
    "completedRequests": len(payload["requests"]),
    "makespanMs": 100.0,
    "throughputRequestsPerSecond": 2.0,
    "throughputOutputTokensPerSecond": 50.0,
}}
output = {{
    "simulated": True,
    "costModelVersion": "node-cost",
    "runs": [{{"strategy": "continuous-batching", "summary": summary}}],
}}
print(json.dumps(output))
"""
    node_path.write_text(node_script, encoding="utf-8")
    node_path.chmod(0o755)

    args_path = tmp_path / "node-args.json"
    cwd_path = tmp_path / "node-cwd.txt"
    stdin_path = tmp_path / "node-stdin.json"
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_NODE_ARGS", str(args_path))
    monkeypatch.setenv("FAKE_NODE_CWD", str(cwd_path))
    monkeypatch.setenv("FAKE_NODE_STDIN", str(stdin_path))

    request = _base_request()
    runs = run_llm_server_replay(
        [request],
        llm_server_dir=server_dir,
        profile="node-profile",
        schedulers=("continuous-batching",),
    )

    assert json.loads(args_path.read_text(encoding="utf-8")) == [
        "--import",
        "tsx",
        str(replay_ts),
        "--input",
        "-",
    ]
    assert Path(cwd_path.read_text(encoding="utf-8")) == server_dir
    assert json.loads(stdin_path.read_text(encoding="utf-8")) == {
        "profile": "node-profile",
        "engine": {
            "maxBatchSize": 8,
            "prefillChunkSize": 512,
            "maxNumBatchedTokens": 4096,
            "kv": {"blockSize": 16, "totalBlocks": 2048},
        },
        "schedulers": ["continuous-batching"],
        "requests": [request],
    }
    assert runs["continuous-batching"].cost_model_version == "node-cost"

    missing_dir = tmp_path / "missing-server"
    with pytest.raises(FileNotFoundError):
        run_llm_server_replay(
            [request],
            llm_server_dir=missing_dir,
            schedulers=("continuous-batching",),
        )


def test_run_llm_server_replay_validates_arguments_before_spawning(
    tmp_path: Path,
) -> None:
    valid = [_base_request()]
    for bad_requests in ([], (), "", "not-a-request-list"):
        with pytest.raises(ValueError):
            run_llm_server_replay(
                bad_requests,  # type: ignore[arg-type]
                llm_server_dir=tmp_path,
                replay_cmd=[sys.executable, "-c", "print('{}')"],
            )
    with pytest.raises(ValueError):
        run_llm_server_replay(
            ["not-a-mapping"],  # type: ignore[list-item]
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, "-c", "print('{}')"],
        )
    with pytest.raises(ValueError):
        run_llm_server_replay(
            [{"id": "r00", "arrivalTime": math.nan}],
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, "-c", "print('{}')"],
        )

    engine_params = (
        "max_batch_size",
        "prefill_chunk_size",
        "max_num_batched_tokens",
        "kv_blocks",
        "block_size",
    )
    for param_name in engine_params:
        for bad_value in (0, -1, True, 1.5, "8"):
            with pytest.raises(ValueError):
                run_llm_server_replay(
                    valid,
                    llm_server_dir=tmp_path,
                    replay_cmd=[sys.executable, "-c", "print('{}')"],
                    **{param_name: bad_value},
                )

    for bad_timeout in (0, -0.1, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            run_llm_server_replay(
                valid,
                llm_server_dir=tmp_path,
                replay_cmd=[sys.executable, "-c", "print('{}')"],
                timeout_s=bad_timeout,  # type: ignore[arg-type]
            )

    for bad_schedulers in ((), [], ("cb",), ("unknown",), "fcfs", (123,)):
        with pytest.raises(ValueError):
            run_llm_server_replay(
                valid,
                llm_server_dir=tmp_path,
                replay_cmd=[sys.executable, "-c", "print('{}')"],
                schedulers=bad_schedulers,  # type: ignore[arg-type]
            )

    for bad_profile in ("", "   ", None):
        with pytest.raises(ValueError):
            run_llm_server_replay(
                valid,
                llm_server_dir=tmp_path,
                profile=bad_profile,  # type: ignore[arg-type]
                replay_cmd=[sys.executable, "-c", "print('{}')"],
            )

    for bad_command in ([], "", "python", [123]):
        with pytest.raises(ValueError):
            run_llm_server_replay(
                valid,
                llm_server_dir=tmp_path,
                replay_cmd=bad_command,  # type: ignore[arg-type]
            )


def test_run_llm_server_replay_rejects_subprocess_and_honesty_violations(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="code 3") as exc_info:
        _invoke_fake_replay(tmp_path, mode="nonzero")
    assert "replay failed intentionally" in str(exc_info.value)

    with pytest.raises(RuntimeError, match="timed out"):
        _invoke_fake_replay(tmp_path, mode="timeout", timeout_s=0.05)

    with pytest.raises(ValueError):
        _invoke_fake_replay(tmp_path, mode="bad_json")

    for mode in (
        "top_false",
        "summary_false",
        "empty_cost",
        "missing_cost",
        "missing_runs",
        "bad_summary",
        "dup_strategy",
        "summary_mismatch",
        "noninteger_total",
        "nan_makespan",
    ):
        with pytest.raises(ValueError):
            _invoke_fake_replay(tmp_path, mode=mode)


def test_build_single_parity_report_math_rules_and_fail_closed_validation() -> None:
    trace = _sample_trace()
    trace.requests.append(
        RequestTraceRecord(
            request_id="failed-with-tpot",
            arrival_offset_ms=99.0,
            ok=False,
            tpot_ms=1000.0,
        )
    )
    cb = _sample_sim()
    fcfs = _sample_sim("fcfs", makespan_ms=9000.0, tok_s=220.0)

    report = build_single_parity_report(
        trace,
        {"continuous-batching": cb, "fcfs": fcfs},
    )
    assert report.schema_version == "1.0"
    assert report.kind == "single"
    assert report.passed is True
    assert report.failures == []
    assert report.measured_source == "measured"
    assert report.simulated_source == "llm_server"
    assert report.cost_model_version == cb.cost_model_version
    assert report.provenance is trace.provenance
    assert report.measured_report is trace.report
    assert report.simulated_cb is cb
    assert report.simulated_fcfs is fcfs
    assert report.title == "Real vs Sim Parity · unit-burst"
    assert [delta.metric for delta in report.deltas] == _METRIC_ORDER

    deltas = {delta.metric: delta for delta in report.deltas}
    assert deltas["makespan_ms"].measured == pytest.approx(4000.0)
    assert deltas["makespan_ms"].simulated == pytest.approx(3600.0)
    assert deltas["makespan_ms"].abs_diff == pytest.approx(-400.0)
    assert deltas["makespan_ms"].rel_error_pct == pytest.approx(-10.0)
    assert deltas["ttft_p50_ms"].abs_diff == pytest.approx(10.0)
    assert deltas["ttft_p50_ms"].rel_error_pct == pytest.approx(10.0)
    assert deltas["ttft_p95_ms"].rel_error_pct == pytest.approx(5.0)
    expected_tpot = compute_latency_stats([10.0, 10.0, 12.0, 12.0])
    assert expected_tpot is not None
    assert deltas["tpot_p50_ms"].measured == pytest.approx(expected_tpot.p50)
    assert deltas["tpot_p50_ms"].measured == pytest.approx(11.0)
    assert deltas["tpot_p50_ms"].simulated == pytest.approx(10.0)
    assert deltas["tpot_p50_ms"].abs_diff == pytest.approx(-1.0)
    assert deltas["tpot_p50_ms"].rel_error_pct == pytest.approx(-100.0 / 11.0)
    assert deltas["e2e_p95_ms"].rel_error_pct == pytest.approx(-5.0)
    assert deltas["output_tokens_per_sec"].abs_diff == pytest.approx(50.0)
    assert deltas["output_tokens_per_sec"].rel_error_pct == pytest.approx(10.0)

    inclusive = build_single_parity_report(
        trace,
        {"continuous-batching": cb},
        title="Custom title",
        rules=ParityRules(
            max_makespan_err_pct=10.0,
            max_ttft_p50_err_pct=10.0,
        ),
    )
    assert inclusive.title == "Custom title"
    assert inclusive.passed is True
    assert inclusive.failures == []

    failed = build_single_parity_report(
        trace,
        {"continuous-batching": cb},
        rules=ParityRules(
            max_ttft_p95_err_pct=4.0,
            max_tpot_p50_err_pct=5.0,
            max_throughput_err_pct=50.0,
        ),
    )
    assert failed.passed is False
    assert len(failed.failures) == 2
    assert any("ttft_p95_ms" in failure for failure in failed.failures)
    assert any("tpot_p50_ms" in failure for failure in failed.failures)

    missing_measured = _sample_trace()
    missing_measured.report.ttft_ms = None
    missing_report = build_single_parity_report(
        missing_measured,
        {"continuous-batching": cb},
        rules=ParityRules(max_ttft_p50_err_pct=100.0),
    )
    missing_delta = next(delta for delta in missing_report.deltas if delta.metric == "ttft_p50_ms")
    assert missing_report.passed is False
    assert missing_delta.measured is None
    assert missing_delta.abs_diff is None
    assert missing_delta.rel_error_pct is None
    assert missing_report.failures

    missing_sim = _sample_sim(ttft_p95=None)
    missing_sim_report = build_single_parity_report(
        trace,
        {"continuous-batching": missing_sim},
        rules=ParityRules(max_ttft_p95_err_pct=100.0),
    )
    assert missing_sim_report.passed is False
    assert any("ttft_p95_ms" in failure for failure in missing_sim_report.failures)

    zero_duration = _sample_trace(duration_s=0.0)
    zero_report = build_single_parity_report(
        zero_duration,
        {"continuous-batching": cb},
        rules=ParityRules(max_makespan_err_pct=100.0),
    )
    zero_delta = next(delta for delta in zero_report.deltas if delta.metric == "makespan_ms")
    assert zero_report.passed is False
    assert zero_delta.measured == 0.0
    assert zero_delta.abs_diff == pytest.approx(3600.0)
    assert zero_delta.rel_error_pct is None

    with pytest.raises(ValueError):
        build_single_parity_report(trace, {})
    with pytest.raises(ValueError):
        build_single_parity_report(trace, {"fcfs": fcfs})
    with pytest.raises(ValueError):
        build_single_parity_report(trace, {"continuous-batching": _sample_sim(simulated=False)})
    with pytest.raises(ValueError):
        build_single_parity_report(
            trace,
            {
                "continuous-batching": cb,
                "fcfs": _sample_sim("fcfs", simulated=False),
            },
        )
    with pytest.raises(ValueError):
        build_single_parity_report(
            trace,
            {"continuous-batching": _sample_sim(cost_model_version="")},
        )
    for bad_limit in (-0.01, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            build_single_parity_report(
                trace,
                {"continuous-batching": cb},
                rules=ParityRules(
                    max_makespan_err_pct=bad_limit  # type: ignore[arg-type]
                ),
            )


def test_build_ladder_parity_report_steps_peaks_ties_and_rules() -> None:
    traces = {
        16: _sample_trace(scenario="c16", tok_s=730.0, ttft_p95=750.0),
        1: _sample_trace(scenario="c1", tok_s=220.0, ttft_p95=75.0),
        8: _sample_trace(scenario="c8", tok_s=760.0, ttft_p95=440.0),
    }
    fcfs = _sample_sim("fcfs", tok_s=200.0)
    sims = {
        16: {"continuous-batching": _sample_sim(tok_s=1300.0, ttft_p95=520.0)},
        1: {"continuous-batching": _sample_sim(tok_s=225.0, ttft_p95=70.0)},
        8: {
            "continuous-batching": _sample_sim(tok_s=1100.0, ttft_p95=320.0),
            "fcfs": fcfs,
        },
    }

    report = build_ladder_parity_report(traces, sims)
    assert report.kind == "ladder"
    assert report.schema_version == "1.0"
    assert report.passed is True
    assert report.failures == []
    assert report.measured_source == "measured"
    assert report.simulated_source == "llm_server"
    assert report.cost_model_version == "measured-m5-q4-0.5b"
    assert report.provenance is traces[1].provenance
    assert [step.concurrency for step in report.steps] == [1, 8, 16]
    assert report.measured_peak_concurrency == 8
    assert report.simulated_peak_concurrency == 16

    step_eight = next(step for step in report.steps if step.concurrency == 8)
    assert step_eight.measured_rps == pytest.approx(traces[8].report.rps)
    assert step_eight.measured_tok_s == pytest.approx(760.0)
    assert step_eight.measured_ttft_p50_ms == pytest.approx(100.0)
    assert step_eight.measured_ttft_p95_ms == pytest.approx(440.0)
    assert step_eight.measured_tpot_p50_ms == pytest.approx(11.0)
    assert step_eight.measured_e2e_p95_ms == pytest.approx(1000.0)
    assert step_eight.simulated_cb is sims[8]["continuous-batching"]
    assert step_eight.simulated_fcfs is fcfs
    assert [delta.metric for delta in step_eight.deltas] == _METRIC_ORDER
    throughput_delta = next(
        delta for delta in step_eight.deltas if delta.metric == "output_tokens_per_sec"
    )
    assert throughput_delta.abs_diff == pytest.approx(340.0)
    assert throughput_delta.rel_error_pct == pytest.approx(340.0 / 760.0 * 100.0)

    ties = {
        8: _sample_trace(scenario="tie-8", tok_s=500.0),
        4: _sample_trace(scenario="tie-4", tok_s=500.0),
        2: _sample_trace(scenario="tie-2", tok_s=100.0),
    }
    tie_sims = {
        8: {"continuous-batching": _sample_sim(tok_s=600.0)},
        4: {"continuous-batching": _sample_sim(tok_s=600.0)},
        2: {"continuous-batching": _sample_sim(tok_s=100.0)},
    }
    tied = build_ladder_parity_report(ties, tie_sims)
    assert tied.measured_peak_concurrency == 4
    assert tied.simulated_peak_concurrency == 4

    gated = build_ladder_parity_report(
        traces,
        sims,
        rules=ParityRules(max_ttft_p95_err_pct=10.0),
    )
    assert gated.passed is False
    assert any("concurrency 8: ttft_p95_ms" in item for item in gated.failures)
    assert any("concurrency 16: ttft_p95_ms" in item for item in gated.failures)
    assert not any("concurrency 1:" in item for item in gated.failures)

    with pytest.raises(ValueError):
        build_ladder_parity_report({}, sims)
    for bad_concurrency in (0, -1, True, "8"):
        with pytest.raises(ValueError):
            build_ladder_parity_report(
                {bad_concurrency: traces[1]},  # type: ignore[dict-item]
                sims,
            )
    with pytest.raises(ValueError):
        build_ladder_parity_report(traces, {1: sims[1], 8: sims[8]})
    with pytest.raises(ValueError):
        build_ladder_parity_report(
            {1: traces[1]},
            {1: {"fcfs": _sample_sim("fcfs")}},
        )
    with pytest.raises(ValueError):
        build_ladder_parity_report(
            {1: traces[1]},
            {1: {"continuous-batching": _sample_sim(simulated=False)}},
        )
    with pytest.raises(ValueError):
        build_ladder_parity_report(
            {1: traces[1]},
            {
                1: {
                    "continuous-batching": _sample_sim(),
                    "fcfs": _sample_sim("fcfs", simulated=False),
                }
            },
        )
    with pytest.raises(ValueError):
        build_ladder_parity_report(
            {1: traces[1]},
            {1: sims[1]},
            rules=ParityRules(max_throughput_err_pct=math.nan),
        )


def test_render_parity_markdown_labels_tables_status_and_secret_redaction() -> None:
    secret = 'sk-"unit\\secret-123'
    escaped_secret = json.dumps(secret)[1:-1]
    trace = _sample_trace(secret=secret)
    cb = _sample_sim()
    fcfs = _sample_sim("fcfs", makespan_ms=9000.0, tok_s=220.0)
    report = build_single_parity_report(
        trace,
        {"continuous-batching": cb, "fcfs": fcfs},
        title=f"Parity {secret}",
        rules=ParityRules(max_makespan_err_pct=5.0),
    )
    report.failures.append(f"forced failure with {secret}")
    report.notes.append(f"note with {secret}")

    markdown = render_parity_markdown(report, api_key=secret)
    assert "MEASURED" in markdown
    assert "SIMULATED" in markdown
    assert "cost_model_version" in markdown
    assert cb.cost_model_version in markdown
    assert "**FAIL**" in markdown
    assert "Simulated FCFS Reference" in markdown
    assert "9000" in markdown
    assert "forced failure with" in markdown
    assert "***" in markdown
    assert secret not in markdown
    assert escaped_secret not in markdown
    for metric in _METRIC_ORDER:
        assert metric in markdown

    passing = build_single_parity_report(trace, {"continuous-batching": cb})
    passing_markdown = render_parity_markdown(passing, api_key=secret)
    assert "**PASS**" in passing_markdown
    assert "No failures." in passing_markdown
    assert render_parity_markdown(passing, api_key="") == render_parity_markdown(passing)

    traces = {
        1: _sample_trace(scenario=f"c1-{secret}", tok_s=220.0, ttft_p95=75.0),
        8: _sample_trace(scenario=f"c8-{secret}", tok_s=760.0, ttft_p95=440.0),
        16: _sample_trace(scenario=f"c16-{secret}", tok_s=730.0, ttft_p95=750.0),
    }
    sims = {
        1: {"continuous-batching": _sample_sim(tok_s=225.0, ttft_p95=70.0)},
        8: {
            "continuous-batching": _sample_sim(tok_s=1100.0, ttft_p95=320.0),
            "fcfs": _sample_sim("fcfs", tok_s=200.0),
        },
        16: {"continuous-batching": _sample_sim(tok_s=1300.0, ttft_p95=520.0)},
    }
    ladder = build_ladder_parity_report(
        traces,
        sims,
        title=f"Ladder {secret}",
        rules=ParityRules(max_ttft_p95_err_pct=10.0),
    )
    ladder_markdown = render_parity_markdown(ladder, api_key=secret)
    assert "Concurrency Ladder" in ladder_markdown
    assert "**FAIL**" in ladder_markdown
    assert "SIMULATED FCFS tok/s" in ladder_markdown
    assert "concurrency 8: ttft_p95_ms" in ladder_markdown
    assert "Per-Step Metric Deltas" in ladder_markdown
    assert "***" in ladder_markdown
    assert secret not in ladder_markdown
    assert escaped_secret not in ladder_markdown


@pytest.mark.parametrize(
    "secret",
    [
        "sk-v7b-unit-secret-123",
        'sk-"v7b\\unit-secret',
    ],
)
def test_write_parity_artifacts_redacts_full_outputs_and_roundtrips(
    tmp_path: Path,
    secret: str,
) -> None:
    trace = _sample_trace(secret=secret)
    report = build_single_parity_report(
        trace,
        {"continuous-batching": _sample_sim()},
        title=f"Report {secret}",
        rules=ParityRules(max_makespan_err_pct=5.0),
    )
    report.failures.append(f"failure mentions {secret}")
    report.notes.append(f"notes mention {secret}")

    out_dir = tmp_path / "nested" / "artifacts"
    json_path, md_path = write_parity_artifacts(report, out_dir, api_key=secret)
    assert json_path == out_dir / "parity.json"
    assert md_path == out_dir / "parity.md"
    assert json_path.is_file()
    assert md_path.is_file()

    json_text = json_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    escaped_secret = json.dumps(secret)[1:-1]
    assert secret not in json_text
    assert secret not in md_text
    assert escaped_secret not in json_text
    assert escaped_secret not in md_text
    assert "***" in json_text
    assert "***" in md_text
    assert "MEASURED" in md_text
    assert "SIMULATED" in md_text
    assert "cost_model_version" in md_text

    loaded = ParityReport.from_dict(json.loads(json_text))
    assert loaded.kind == "single"
    assert loaded.cost_model_version == "measured-m5-q4-0.5b"
    assert any("***" in failure for failure in loaded.failures)
    assert any("***" in note for note in loaded.notes)


def test_audit_script_usage_and_runtime_errors_exit_1_without_traceback(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "v7_sim_parity_audit.py"

    bad_flag = subprocess.run(
        [sys.executable, str(script), "--not-a-real-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_flag.returncode == 1
    assert "Traceback" not in bad_flag.stderr
    assert "error:" in bad_flag.stderr

    directory_as_json_out = tmp_path / "json-out-dir"
    directory_as_json_out.mkdir()
    bad_out = subprocess.run(
        [sys.executable, str(script), "--json-out", str(directory_as_json_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_out.returncode == 1
    assert "Traceback" not in bad_out.stderr
    assert "error:" in bad_out.stderr


def test_real_llm_server_replay_integration_when_available() -> None:
    if not REAL_REPLAY_TS.is_file() or shutil.which("node") is None:
        pytest.skip("local llm_server replay.ts or node is unavailable")

    trace = _sample_trace()
    requests = trace_to_sim_requests(trace)
    runs = run_llm_server_replay(
        requests,
        llm_server_dir=REAL_LLM_SERVER_DIR,
        profile="measured-m5-q4-0.5b",
        timeout_s=60.0,
    )

    assert set(runs) == {"continuous-batching", "fcfs"}
    for snapshot in runs.values():
        assert snapshot.simulated is True
        assert snapshot.cost_model_version == "measured-m5-q4-0.5b"
        assert snapshot.total_requests == 4
        assert snapshot.completed_requests == 4
        assert snapshot.makespan_ms > 0.0
        assert snapshot.output_tokens_per_sec > 0.0
        assert snapshot.ttft_p50_ms is not None
        assert snapshot.tpot_p50_ms is not None

    report = build_single_parity_report(trace, runs)
    assert report.kind == "single"
    assert report.passed is True
    assert len(report.deltas) == 6
    assert report.cost_model_version == "measured-m5-q4-0.5b"


def test_run_llm_server_replay_passes_and_validates_cost_overrides(tmp_path: Path) -> None:
    captured_path = tmp_path / "captured.json"
    fake_script = tmp_path / "fake_replay.py"
    fake_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "payload = json.loads(sys.stdin.read())",
                f"Path({str(captured_path)!r}).write_text(json.dumps(payload), encoding='utf-8')",
                "print(json.dumps({",
                "  'schemaVersion': '1.0',",
                "  'simulated': True,",
                "  'costModelVersion': f\"{payload['profile']}+override\",",
                "  'runs': [{",
                "    'strategy': 'continuous-batching',",
                "    'summary': {",
                "      'simulated': True,",
                "      'totalRequests': len(payload['requests']),",
                "      'completedRequests': len(payload['requests']),",
                "      'makespanMs': 120.0,",
                "      'throughputRequestsPerSecond': 10.0,",
                "      'throughputOutputTokensPerSecond': 250.0,",
                "      'ttftMs': {'p50': 20.0, 'p95': 30.0},",
                "      'tpotMs': {'p50': 4.0, 'p95': 5.0},",
                "      'e2eMs': {'p95': 100.0},",
                "      'avgDecodeBatchSize': 2.0,",
                "      'prefixCache': {'tokenHitRate': 0.0},",
                "      'kvPeakPhysicalBlocks': 8,",
                "    },",
                "  }],",
                "}))",
            ]
        ),
        encoding="utf-8",
    )

    trace = _sample_trace()
    requests = trace_to_sim_requests(trace)
    runs = run_llm_server_replay(
        requests,
        llm_server_dir=tmp_path,
        schedulers=("continuous-batching",),
        cost_overrides={"decodeBaseMs": 4.5, "decodeFlopsPerSecond": 500_000_000_000.0},
        replay_cmd=[sys.executable, str(fake_script)],
    )
    assert runs["continuous-batching"].cost_model_version == "measured-m5-q4-0.5b+override"
    captured = json.loads(captured_path.read_text(encoding="utf-8"))
    assert captured["engine"]["cost"] == {
        "decodeBaseMs": 4.5,
        "decodeFlopsPerSecond": 500_000_000_000.0,
    }

    with pytest.raises(ValueError, match="unsupported cost override"):
        run_llm_server_replay(
            requests,
            llm_server_dir=tmp_path,
            cost_overrides={"notACostField": 1.0},
            replay_cmd=[sys.executable, str(fake_script)],
        )
    for bad_value in (True, math.nan, math.inf, "1.0"):
        with pytest.raises(ValueError, match="finite number"):
            run_llm_server_replay(
                requests,
                llm_server_dir=tmp_path,
                cost_overrides={"decodeBaseMs": bad_value},  # type: ignore[dict-item]
                replay_cmd=[sys.executable, str(fake_script)],
            )
