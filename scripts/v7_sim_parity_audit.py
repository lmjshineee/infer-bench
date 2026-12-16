#!/usr/bin/env python3
"""Deterministic adversarial parity audit for V7B sim_bridge."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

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

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CHECK_FAILED = 2


class _UsageError(Exception):
    """Argument parsing error mapped to exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _check_result(name: str, failures: list[str]) -> dict[str, Any]:
    return {"name": name, "passed": not failures, "failures": failures}


def _expect_value_error(
    failures: list[str],
    label: str,
    callback: Callable[[], Any],
) -> None:
    try:
        callback()
    except ValueError:
        return
    except Exception as exc:
        failures.append(f"{label}: expected ValueError, got {type(exc).__name__}")
    else:
        failures.append(f"{label}: expected ValueError, but call succeeded")


def _expect(failures: list[str], label: str, condition: bool) -> None:
    if not condition:
        failures.append(label)


def _approx(left: float | None, right: float) -> bool:
    return left is not None and math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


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


def _make_trace(
    *,
    scenario: str = "audit-burst",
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
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=scenario,
        target_url=target_url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            runtime_version="audit",
            model=f"audit-model-{secret}" if secret else "audit-model",
            model_sha256="a" * 64,
            server_args={"parallel": 8, "api_key": secret} if secret else {"parallel": 8},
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
        tpot_p95_ms=None if tpot_p50 is None else tpot_p50 * 1.2,
        e2e_p95_ms=e2e_p95,
        avg_decode_batch_size=3.2,
        prefix_token_hit_rate=0.375,
        kv_peak_physical_blocks=128,
    )


def _check_missing_token_counts_fail_closed() -> dict[str, Any]:
    failures: list[str] = []

    missing_prompt = _make_trace()
    missing_prompt.requests[0].prompt_tokens = None
    _expect_value_error(
        failures,
        "missing prompt_tokens",
        lambda: trace_to_sim_requests(missing_prompt),
    )

    zero_prompt = _make_trace()
    zero_prompt.requests[1].prompt_tokens = 0
    _expect_value_error(
        failures,
        "zero prompt_tokens",
        lambda: trace_to_sim_requests(zero_prompt),
    )

    zero_output = _make_trace()
    zero_output.requests[2].output_tokens = 0
    _expect_value_error(
        failures,
        "zero output_tokens",
        lambda: trace_to_sim_requests(zero_output),
    )

    negative_output = _make_trace()
    negative_output.requests[3].output_tokens = -1
    _expect_value_error(
        failures,
        "negative output_tokens",
        lambda: trace_to_sim_requests(negative_output),
    )

    bool_prompt = _make_trace()
    bool_prompt.requests[0].prompt_tokens = True  # type: ignore[assignment]
    _expect_value_error(
        failures,
        "bool prompt_tokens",
        lambda: trace_to_sim_requests(bool_prompt),
    )

    no_success = _make_trace()
    for request in no_success.requests:
        request.ok = False
    _expect_value_error(
        failures,
        "no successful requests",
        lambda: trace_to_sim_requests(no_success),
    )

    invalid_prefix = _make_trace()
    invalid_prefix.requests[1].prefix_tokens = 999
    _expect_value_error(
        failures,
        "prefix_tokens larger than prompt_tokens",
        lambda: trace_to_sim_requests(invalid_prefix),
    )

    return _check_result("missing_token_counts_fail_closed", failures)


_FAKE_REPLAY_SCRIPT = """
import json
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
payload = json.loads(sys.stdin.read())
simulated_summary = {
    "strategy": "continuous-batching",
    "simulated": mode != "summary_false",
    "totalRequests": len(payload["requests"]),
    "completedRequests": len(payload["requests"]),
    "makespanMs": 1000.0,
    "throughputRequestsPerSecond": 1.0,
    "throughputOutputTokensPerSecond": 100.0,
    "ttftMs": {"p50": 100.0, "p95": 120.0},
    "tpotMs": {"p50": 10.0, "p95": 12.0},
    "e2eMs": {"p95": 500.0},
    "avgDecodeBatchSize": 1.0,
    "prefixCache": {"tokenHitRate": 0.5},
    "kvPeakPhysicalBlocks": 64,
}
top_simulated = mode != "top_false"
cost_model = "" if mode == "empty_cost" else "audit-cost-model"
out = {
    "schemaVersion": "1.0",
    "simulated": top_simulated,
    "costModelVersion": cost_model,
    "runs": [{"strategy": "continuous-batching", "summary": simulated_summary}],
}
print(json.dumps(out))
""".strip()


def _check_simulated_label_enforcement(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    replay_script = work / "fake_replay.py"
    replay_script.write_text(_FAKE_REPLAY_SCRIPT + "\n", encoding="utf-8")
    requests = trace_to_sim_requests(_make_trace())

    def invoke(mode: str) -> Any:
        return run_llm_server_replay(
            requests,
            llm_server_dir=work,
            replay_cmd=[sys.executable, str(replay_script), mode],
        )

    try:
        valid_runs = invoke("ok")
        snapshot = valid_runs.get("continuous-batching")
        _expect(
            failures,
            "valid simulated replay did not produce a continuous-batching snapshot",
            snapshot is not None and snapshot.simulated is True,
        )
    except Exception as exc:
        failures.append(f"valid simulated replay was rejected with {type(exc).__name__}")

    _expect_value_error(
        failures,
        "top-level simulated=false was accepted",
        lambda: invoke("top_false"),
    )
    _expect_value_error(
        failures,
        "summary.simulated=false was accepted",
        lambda: invoke("summary_false"),
    )
    _expect_value_error(
        failures,
        "empty costModelVersion was accepted",
        lambda: invoke("empty_cost"),
    )

    return _check_result("simulated_label_enforcement", failures)


def _check_parity_math_and_gate_invariants() -> dict[str, Any]:
    failures: list[str] = []
    trace = _make_trace()
    sim = _sample_sim()

    report = build_single_parity_report(
        trace,
        {"continuous-batching": sim},
        rules=ParityRules(
            max_makespan_err_pct=15.0,
            max_ttft_p50_err_pct=15.0,
        ),
    )
    deltas = {delta.metric: delta for delta in report.deltas}
    _expect(failures, "single report should pass 15% gates", report.passed is True)
    _expect(failures, "single passing report has failures", not report.failures)

    makespan = deltas.get("makespan_ms")
    ttft_p50 = deltas.get("ttft_p50_ms")
    ttft_p95 = deltas.get("ttft_p95_ms")
    tpot_p50 = deltas.get("tpot_p50_ms")
    e2e_p95 = deltas.get("e2e_p95_ms")
    throughput = deltas.get("output_tokens_per_sec")
    if any(item is None for item in (makespan, ttft_p50, ttft_p95, tpot_p50, e2e_p95, throughput)):
        failures.append("single report is missing one or more required metric deltas")
    else:
        assert makespan is not None
        assert ttft_p50 is not None
        assert ttft_p95 is not None
        assert tpot_p50 is not None
        assert e2e_p95 is not None
        assert throughput is not None
        _expect(
            failures,
            "makespan sign must be simulated - measured (-400)",
            _approx(makespan.abs_diff, -400.0) and _approx(makespan.rel_error_pct, -10.0),
        )
        _expect(
            failures,
            "ttft_p50 sign must be simulated - measured (+10)",
            _approx(ttft_p50.abs_diff, 10.0) and _approx(ttft_p50.rel_error_pct, 10.0),
        )
        _expect(
            failures,
            "ttft_p95 relative error must be +5%",
            _approx(ttft_p95.abs_diff, 10.0) and _approx(ttft_p95.rel_error_pct, 5.0),
        )
        _expect(
            failures,
            "tpot_p50 must use per-request tpot_ms P50 (11.0), not flattened itl_ms",
            _approx(tpot_p50.measured, 11.0)
            and _approx(tpot_p50.abs_diff, -1.0)
            and _approx(tpot_p50.rel_error_pct, -100.0 / 11.0),
        )
        _expect(
            failures,
            "e2e_p95 relative error must be -5%",
            _approx(e2e_p95.abs_diff, -50.0) and _approx(e2e_p95.rel_error_pct, -5.0),
        )
        _expect(
            failures,
            "throughput relative error must be +10%",
            _approx(throughput.abs_diff, 50.0) and _approx(throughput.rel_error_pct, 10.0),
        )

    tight = build_single_parity_report(
        trace,
        {"continuous-batching": sim},
        rules=ParityRules(max_makespan_err_pct=5.0),
    )
    _expect(failures, "tight makespan gate must fail", tight.passed is False)
    _expect(
        failures,
        "tight makespan gate failure must name makespan_ms",
        any("makespan_ms" in failure for failure in tight.failures),
    )

    missing_trace = _make_trace()
    missing_trace.report.ttft_ms = None
    missing_metric = build_single_parity_report(
        missing_trace,
        {"continuous-batching": sim},
        rules=ParityRules(max_ttft_p50_err_pct=100.0),
    )
    missing_delta = next(delta for delta in missing_metric.deltas if delta.metric == "ttft_p50_ms")
    _expect(
        failures,
        "enabled gate must fail closed when measured/simulated value is None",
        missing_metric.passed is False
        and missing_delta.rel_error_pct is None
        and bool(missing_metric.failures),
    )

    zero_duration = _make_trace(duration_s=0.0)
    zero_gate = build_single_parity_report(
        zero_duration,
        {"continuous-batching": sim},
        rules=ParityRules(max_makespan_err_pct=100.0),
    )
    zero_delta = next(delta for delta in zero_gate.deltas if delta.metric == "makespan_ms")
    _expect(
        failures,
        "zero/negative measured denominator must fail closed with rel_error_pct=None",
        zero_gate.passed is False
        and _approx(zero_delta.abs_diff, 3600.0)
        and zero_delta.rel_error_pct is None,
    )

    _expect_value_error(
        failures,
        "negative threshold must be rejected",
        lambda: build_single_parity_report(
            trace,
            {"continuous-batching": sim},
            rules=ParityRules(max_makespan_err_pct=-0.01),
        ),
    )
    _expect_value_error(
        failures,
        "NaN threshold must be rejected",
        lambda: build_single_parity_report(
            trace,
            {"continuous-batching": sim},
            rules=ParityRules(max_ttft_p50_err_pct=math.nan),
        ),
    )

    ladder_traces = {
        16: _make_trace(scenario="c16", tok_s=730.0, ttft_p95=750.0),
        1: _make_trace(scenario="c1", tok_s=220.0, ttft_p95=75.0),
        8: _make_trace(scenario="c8", tok_s=760.0, ttft_p95=440.0),
    }
    ladder_sims = {
        16: {"continuous-batching": _sample_sim(tok_s=1300.0, ttft_p95=520.0)},
        1: {"continuous-batching": _sample_sim(tok_s=225.0, ttft_p95=70.0)},
        8: {"continuous-batching": _sample_sim(tok_s=1100.0, ttft_p95=320.0)},
    }
    ladder = build_ladder_parity_report(ladder_traces, ladder_sims)
    _expect(
        failures,
        "ladder concurrency steps must be sorted ascending",
        [step.concurrency for step in ladder.steps] == [1, 8, 16],
    )
    _expect(
        failures,
        "ladder peaks must reflect measured=8 and simulated=16",
        ladder.measured_peak_concurrency == 8 and ladder.simulated_peak_concurrency == 16,
    )
    step_eight = next(step for step in ladder.steps if step.concurrency == 8)
    step_eight_throughput = next(
        delta for delta in step_eight.deltas if delta.metric == "output_tokens_per_sec"
    )
    _expect(
        failures,
        "ladder step throughput delta must use simulated - measured",
        _approx(step_eight_throughput.abs_diff, 340.0)
        and _approx(step_eight_throughput.rel_error_pct, 340.0 / 760.0 * 100.0),
    )
    _expect(
        failures,
        "ladder measured TPOT P50 must use per-request tpot_ms values",
        _approx(step_eight.measured_tpot_p50_ms, 11.0),
    )

    tie_traces = {
        8: _make_trace(scenario="c8", tok_s=500.0),
        4: _make_trace(scenario="c4", tok_s=500.0),
        2: _make_trace(scenario="c2", tok_s=100.0),
    }
    tie_sims = {
        8: {"continuous-batching": _sample_sim(tok_s=600.0)},
        4: {"continuous-batching": _sample_sim(tok_s=600.0)},
        2: {"continuous-batching": _sample_sim(tok_s=100.0)},
    }
    tied = build_ladder_parity_report(tie_traces, tie_sims)
    _expect(
        failures,
        "peak ties must choose the smaller concurrency for measured and simulated",
        tied.measured_peak_concurrency == 4 and tied.simulated_peak_concurrency == 4,
    )

    ladder_gate = build_ladder_parity_report(
        ladder_traces,
        ladder_sims,
        rules=ParityRules(max_ttft_p95_err_pct=10.0),
    )
    _expect(
        failures,
        "ladder gate must aggregate per-step failures and stay fail-closed",
        ladder_gate.passed is False
        and any("concurrency 8: ttft_p95_ms" in failure for failure in ladder_gate.failures)
        and any("concurrency 16: ttft_p95_ms" in failure for failure in ladder_gate.failures)
        and not any("concurrency 1:" in failure for failure in ladder_gate.failures),
    )

    return _check_result("parity_math_and_gate_invariants", failures)


def _check_secret_redaction_audit(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    secrets = [
        "sk-v7b-audit-secret-4f9c2d",
        'sk-"v7b\\secret-77',
    ]
    for index, secret in enumerate(secrets):
        trace = _make_trace(secret=secret)
        report = build_single_parity_report(
            trace,
            {"continuous-batching": _sample_sim()},
            title=f"Audit {secret}",
            rules=ParityRules(max_makespan_err_pct=5.0),
        )
        report.failures.append(f"forced failure leaking {secret}")
        report.notes.append(f"note with {secret}")

        markdown = render_parity_markdown(report, api_key=secret)
        _expect(
            failures,
            f"render_parity_markdown leaked secret case {index}",
            secret not in markdown,
        )
        _expect(
            failures,
            f"render_parity_markdown missing redaction marker case {index}",
            "***" in markdown,
        )

        out_dir = work / f"redaction-{index}"
        try:
            json_path, md_path = write_parity_artifacts(report, out_dir, api_key=secret)
        except Exception as exc:
            failures.append(
                f"write_parity_artifacts failed for secret case {index} with {type(exc).__name__}"
            )
            continue

        _expect(
            failures,
            f"artifact names must be parity.json and parity.md for case {index}",
            json_path.name == "parity.json" and md_path.name == "parity.md",
        )
        json_text = json_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")
        _expect(
            failures,
            f"parity.json leaked secret case {index}",
            secret not in json_text,
        )
        _expect(
            failures,
            f"parity.md leaked secret case {index}",
            secret not in md_text,
        )
        escaped_secret = json.dumps(secret)[1:-1]
        _expect(
            failures,
            f"parity.json leaked escaped secret case {index}",
            escaped_secret not in json_text,
        )
        _expect(
            failures,
            f"parity.md leaked escaped secret case {index}",
            escaped_secret not in md_text,
        )
        try:
            loaded = ParityReport.from_dict(json.loads(json_text))
            _expect(
                failures,
                f"redacted parity.json must round-trip for case {index}",
                loaded.kind == "single",
            )
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(
                f"redacted parity.json failed round-trip for secret case {index} "
                f"with {type(exc).__name__}"
            )

    return _check_result("secret_redaction_audit", failures)


def _run_checks() -> list[dict[str, Any]]:
    checks = [
        _check_missing_token_counts_fail_closed(),
        _check_parity_math_and_gate_invariants(),
    ]
    with tempfile.TemporaryDirectory(prefix="v7-sim-bridge-audit-") as temp_dir:
        work = Path(temp_dir)
        checks.insert(1, _check_simulated_label_enforcement(work))
        checks.append(_check_secret_redaction_audit(work))
    return checks


def _print_checks(payload: dict[str, Any], *, json_out: Path | None = None) -> None:
    print("V7B Sim Parity Bridge Adversarial Audit")
    print("=" * 40)
    for check in payload["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}  {check['name']}")
        for failure in check["failures"]:
            print(f"  - {failure}")
    passed_count = sum(1 for check in payload["checks"] if check["passed"])
    print()
    print(
        f"Overall: {'PASS' if payload['passed'] else 'FAIL'} "
        f"({passed_count}/{len(payload['checks'])} checks)"
    )
    if json_out is not None:
        print(f"result written to: {json_out}")


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="v7_sim_parity_audit.py",
        description="Run deterministic V7B sim_bridge adversarial audits.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path to write the JSON result object",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        parser.print_usage(sys.stderr)
        print(f"v7-sim-parity-audit: error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    try:
        checks = _run_checks()
        payload = {
            "schema_version": "1.0",
            "passed": all(check["passed"] for check in checks),
            "checks": checks,
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    except Exception as exc:
        print(
            f"v7-sim-parity-audit: error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_RUNTIME_ERROR

    _print_checks(payload, json_out=args.json_out)
    return EXIT_OK if payload["passed"] else EXIT_CHECK_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
