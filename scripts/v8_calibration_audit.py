#!/usr/bin/env python3
"""Deterministic adversarial calibration audit for V8B calibrator."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from infer_bench.calibrator import (
    calibrate_cost_model,
    render_calibration_markdown,
    render_ts_cost_profile_snippet,
    score_parity_report,
    split_fit_holdout_concurrencies,
    write_calibration_artifacts,
)
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    CalibrationReport,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    RequestTraceRecord,
    TraceProvenance,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CHECK_FAILED = 2

TRUTH_COST = {
    "stepOverheadMs": 1.83,
    "prefillBaseMs": 6.0,
    "prefillMsPerToken": 0.1217,
    "decodeBaseMs": 5.0,
    "decodeMsPerRequest": 0.9,
    "decodeFlopsPerRequest": 716_000_000.0,
    "decodeFlopsPerSecond": 400_000_000_000.0,
}

BASE_COST = {
    "stepOverheadMs": 1.83,
    "prefillBaseMs": 2.17,
    "prefillMsPerToken": 0.1217,
    "decodeBaseMs": 2.67,
    "decodeMsPerRequest": 0.086,
    "decodeFlopsPerRequest": 716_000_000.0,
    "decodeFlopsPerSecond": 1_000_000_000_000.0,
}


class _UsageError(Exception):
    """Argument parsing error mapped to exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _check_result(name: str, failures: list[str]) -> dict[str, Any]:
    return {"name": name, "passed": not failures, "failures": failures}


def _expect(failures: list[str], label: str, condition: bool) -> None:
    if not condition:
        failures.append(label)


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


def _make_trace(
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
            request_id=f"c{concurrency}-r{index}",
            arrival_offset_ms=float(index * 5),
            ok=True,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=0,
            ttft_ms=metrics["ttft_p50"] if index < 2 else metrics["ttft_p95"],
            first_content_ms=metrics["ttft_p95"],
            tpot_ms=metrics["tpot_p50"],
            itl_ms=[metrics["tpot_p50"]] * 4,
            e2e_ms=metrics["e2e_p95"],
            reasoning_chunks=0,
            content_chunks=4,
        )
        for index in range(4)
    ]
    report = BenchmarkReport(
        scenario=f"v8-audit-c{concurrency}",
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
        scenario=f"v8-audit-c{concurrency}",
        target_url=url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            model=f"qwen2.5-0.5b-{secret}" if secret else "qwen2.5-0.5b",
            model_sha256="a" * 64,
            server_args={"api_key": secret} if secret else {},
            temperature=0.0,
            cache_prompt=True,
        ),
        report=report,
        requests=requests,
    )


def _sample_parity(*, rel_error: float | None = 5.0) -> ParityReport:
    return ParityReport(
        schema_version="1.0",
        kind="ladder",
        title="audit-score",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model="qwen2.5-0.5b"),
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
                    ParityMetricDelta(
                        "output_tokens_per_sec",
                        200.0,
                        210.0,
                        10.0,
                        rel_error,
                    ),
                    ParityMetricDelta("ttft_p95_ms", 25.0, 26.0, 1.0, 4.0),
                ],
            )
        ],
    )


_FAKE_REPLAY_SCRIPT = r'''
import json
import sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
reqs = payload["requests"]
first_id = reqs[0]["id"]
concurrency = int(first_id.split("-")[0][1:])
engine_cost = payload.get("engine", {}).get("cost", {})
log_path = sys.argv[1] if len(sys.argv) > 1 else ""
base_profile = payload.get("profile", "base")
has_cost = bool(engine_cost)
version = f"{base_profile}+override" if has_cost else base_profile
if log_path:
    with Path(log_path).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "concurrency": concurrency,
                    "cost": engine_cost,
                    "cost_model_version": version,
                }
            )
            + "\n"
        )
flops = float(engine_cost.get("decodeFlopsPerSecond", 1000000000000.0))
decode_base = float(engine_cost.get("decodeBaseMs", 2.67))
decode_req = float(engine_cost.get("decodeMsPerRequest", 0.086))
prefill_base = float(engine_cost.get("prefillBaseMs", 2.17))
tok_s = (flops / 1e9) * concurrency / (1.0 + 0.1 * concurrency) * 0.4
ttft_p95 = prefill_base + 14.0 * concurrency
ttft_p50 = ttft_p95 * 0.8
tpot_p50 = decode_base + decode_req * concurrency
e2e_p95 = ttft_p95 + 32.0 * tpot_p50
makespan_ms = e2e_p95 * 1.1
summary = {
    "simulated": True,
    "totalRequests": len(reqs),
    "completedRequests": len(reqs),
    "makespanMs": makespan_ms,
    "throughputRequestsPerSecond": len(reqs) / (makespan_ms / 1000.0),
    "throughputOutputTokensPerSecond": tok_s,
    "ttftMs": {"p50": ttft_p50, "p95": ttft_p95},
    "tpotMs": {"p50": tpot_p50, "p95": tpot_p50 * 1.1},
    "e2eMs": {"p95": e2e_p95},
    "avgDecodeBatchSize": float(concurrency),
    "prefixCache": {"tokenHitRate": 0.0},
    "kvPeakPhysicalBlocks": concurrency * 4,
}
schedulers = payload.get("schedulers", ["continuous-batching"])
print(
    json.dumps(
        {
            "schemaVersion": "1.0",
            "simulated": True,
            "costModelVersion": version,
            "runs": [
                {"strategy": scheduler, "summary": summary}
                for scheduler in schedulers
            ],
        }
    )
)
'''.strip()


def _write_replay(base_dir: Path) -> tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    script_path = base_dir / "fake_replay.py"
    log_path = base_dir / "invocations.jsonl"
    script_path.write_text(_FAKE_REPLAY_SCRIPT + "\n", encoding="utf-8")
    return script_path, log_path


def _check_invalid_cost_bounds_fail_closed(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    script_path, log_path = _write_replay(work / "invalid")
    replay_cmd = [sys.executable, str(script_path), str(log_path)]
    traces = {c: _make_trace(c, TRUTH_COST) for c in (1, 2, 4, 8)}

    def calibrate(**overrides: Any) -> CalibrationReport:
        step_traces = overrides.pop("traces", traces)
        kwargs: dict[str, Any] = {
            "llm_server_dir": work,
            "base_profile": "measured-m5-q4-0.5b",
            "base_cost": dict(BASE_COST),
            "calibrated_profile_id": "calibrated-v8-audit",
            "tunable_params": ("decodeFlopsPerSecond", "prefillBaseMs"),
            "max_evaluations": 4,
            "replay_cmd": replay_cmd,
        }
        kwargs.update(overrides)
        return calibrate_cost_model(step_traces, **kwargs)

    _expect_value_error(
        failures,
        "empty concurrency ladder must be rejected",
        lambda: split_fit_holdout_concurrencies([]),
    )
    _expect_value_error(
        failures,
        "duplicate concurrencies must be rejected",
        lambda: split_fit_holdout_concurrencies([1, 2, 2]),
    )
    _expect_value_error(
        failures,
        "zero concurrency must be rejected",
        lambda: split_fit_holdout_concurrencies([0, 1]),
    )
    _expect_value_error(
        failures,
        "bool concurrency must be rejected",
        lambda: split_fit_holdout_concurrencies([True, 2]),
    )
    _expect_value_error(
        failures,
        "holdout outside concurrencies must be rejected",
        lambda: split_fit_holdout_concurrencies([1, 2, 4], holdout_concurrencies=[8]),
    )
    _expect_value_error(
        failures,
        "holdout containing every concurrency must be rejected",
        lambda: split_fit_holdout_concurrencies([1, 2, 4], holdout_concurrencies=[1, 2, 4]),
    )
    _expect_value_error(
        failures,
        "duplicate holdout concurrency must be rejected",
        lambda: split_fit_holdout_concurrencies([1, 2, 4], holdout_concurrencies=[2, 2]),
    )

    valid_parity = _sample_parity()
    _expect_value_error(
        failures,
        "score must fail closed on missing metric",
        lambda: score_parity_report(valid_parity, objective_metrics=("e2e_p95_ms",)),
    )
    _expect_value_error(
        failures,
        "score must fail closed on missing concurrency",
        lambda: score_parity_report(valid_parity, concurrencies=[1, 2]),
    )
    _expect_value_error(
        failures,
        "score must fail closed on empty objective metrics",
        lambda: score_parity_report(valid_parity, objective_metrics=()),
    )
    _expect_value_error(
        failures,
        "score must fail closed on unknown objective metric",
        lambda: score_parity_report(valid_parity, objective_metrics=("bogus",)),
    )
    _expect_value_error(
        failures,
        "score must fail closed on None rel_error_pct",
        lambda: score_parity_report(_sample_parity(rel_error=None)),
    )
    _expect_value_error(
        failures,
        "score must fail closed on NaN rel_error_pct",
        lambda: score_parity_report(_sample_parity(rel_error=math.nan)),
    )

    _expect_value_error(
        failures,
        "snippet must reject unknown cost key",
        lambda: render_ts_cost_profile_snippet("id", "label", {"unknownField": 1.0}),
    )
    _expect_value_error(
        failures,
        "snippet must reject negative cost value",
        lambda: render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": -1.0}),
    )
    _expect_value_error(
        failures,
        "snippet must reject NaN cost value",
        lambda: render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": math.nan}),
    )
    _expect_value_error(
        failures,
        "snippet must reject unpaired roofline flops",
        lambda: render_ts_cost_profile_snippet("id", "label", {"decodeFlopsPerSecond": 1e12}),
    )

    invalid_cost_cases = [
        ("unknown cost key", {"unknownField": 1.0}),
        ("negative decodeBaseMs", {"decodeBaseMs": -1.0}),
        ("zero prefillMsPerToken", {"prefillMsPerToken": 0.0}),
        ("zero decodeMsPerRequest", {"decodeMsPerRequest": 0.0}),
        ("NaN cost value", {"decodeBaseMs": math.nan}),
        ("infinite cost value", {"decodeBaseMs": math.inf}),
        ("bool cost value", {"decodeBaseMs": True}),
    ]
    for label, patch in invalid_cost_cases:
        bad_cost = dict(BASE_COST)
        bad_cost.update(patch)
        _expect_value_error(
            failures,
            f"base_cost {label} must be rejected",
            lambda bad_cost=bad_cost: calibrate(base_cost=bad_cost),
        )
    unpaired_cost = dict(BASE_COST)
    unpaired_cost.pop("decodeFlopsPerRequest")
    _expect_value_error(
        failures,
        "base_cost unpaired decodeFlopsPerSecond must be rejected",
        lambda: calibrate(base_cost=unpaired_cost),
    )

    _expect_value_error(
        failures,
        "empty tunable_params must be rejected",
        lambda: calibrate(tunable_params=()),
    )
    _expect_value_error(
        failures,
        "duplicate tunable_params must be rejected",
        lambda: calibrate(tunable_params=("decodeBaseMs", "decodeBaseMs")),
    )
    _expect_value_error(
        failures,
        "unknown tunable parameter must be rejected",
        lambda: calibrate(tunable_params=("bogus",)),
    )
    no_step_cost = dict(BASE_COST)
    no_step_cost.pop("stepOverheadMs")
    _expect_value_error(
        failures,
        "tunable parameter absent from base_cost must be rejected",
        lambda: calibrate(base_cost=no_step_cost, tunable_params=("stepOverheadMs",)),
    )
    _expect_value_error(
        failures,
        "max_evaluations=0 must be rejected",
        lambda: calibrate(max_evaluations=0),
    )
    _expect_value_error(
        failures,
        "bool max_evaluations must be rejected",
        lambda: calibrate(max_evaluations=True),
    )
    _expect_value_error(
        failures,
        "empty step_traces must be rejected",
        lambda: calibrate(traces={}),
    )
    _expect_value_error(
        failures,
        "zero concurrency key must be rejected",
        lambda: calibrate(traces={0: traces[1]}),
    )
    _expect_value_error(
        failures,
        "bool concurrency key must be rejected",
        lambda: calibrate(traces={True: traces[1]}),
    )
    _expect_value_error(
        failures,
        "non-trace value must be rejected",
        lambda: calibrate(traces={1: {"not": "a trace"}}),
    )
    _expect_value_error(
        failures,
        "empty base_profile must be rejected",
        lambda: calibrate(base_profile="   "),
    )
    _expect_value_error(
        failures,
        "empty calibrated_profile_id must be rejected",
        lambda: calibrate(calibrated_profile_id=""),
    )
    _expect_value_error(
        failures,
        "negative rules threshold must be rejected",
        lambda: calibrate(rules=ParityRules(max_ttft_p95_err_pct=-1.0)),
    )
    _expect_value_error(
        failures,
        "non-positive max_batch_size must be rejected",
        lambda: calibrate(max_batch_size=0),
    )
    _expect_value_error(
        failures,
        "max_num_batched_tokens below max_batch_size must be rejected",
        lambda: calibrate(max_batch_size=16, max_num_batched_tokens=8),
    )
    _expect_value_error(
        failures,
        "empty objective_metrics must be rejected",
        lambda: calibrate(objective_metrics=()),
    )

    _expect(
        failures,
        "invalid inputs must fail closed before invoking any replay subprocess",
        not log_path.exists() or log_path.read_text(encoding="utf-8") == "",
    )
    return _check_result("invalid_cost_bounds_fail_closed", failures)


def _check_holdout_isolation_no_leakage(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    script_path, log_path = _write_replay(work / "isolation")
    ladder = [1, 2, 4, 8]
    traces = {c: _make_trace(c, TRUTH_COST) for c in ladder}
    expected_fit, expected_holdout = split_fit_holdout_concurrencies(ladder)
    max_evaluations = 8
    report = calibrate_cost_model(
        traces,
        llm_server_dir=work,
        base_profile="measured-m5-q4-0.5b",
        base_cost=BASE_COST,
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        tunable_params=("decodeFlopsPerSecond", "prefillBaseMs"),
        max_evaluations=max_evaluations,
        replay_cmd=[sys.executable, str(script_path), str(log_path)],
    )
    _expect(
        failures,
        "fit concurrencies must match deterministic split",
        report.fit_concurrencies == expected_fit,
    )
    _expect(
        failures,
        "holdout concurrencies must match deterministic split",
        report.holdout_concurrencies == expected_holdout,
    )
    if not log_path.is_file():
        failures.append("replay invocation log was not created")
        return _check_result("holdout_isolation_no_leakage", failures)

    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ladder_len = len(ladder)
    _expect(
        failures,
        "expected at least baseline and final full-ladder replay blocks",
        len(invocations) >= 2 * ladder_len,
    )
    baseline = invocations[:ladder_len]
    final = invocations[-ladder_len:]
    intermediate = invocations[ladder_len:-ladder_len] if len(invocations) > 2 * ladder_len else []
    _expect(
        failures,
        "baseline replay must cover the full ladder exactly once in ascending order",
        [item["concurrency"] for item in baseline] == ladder,
    )
    _expect(
        failures,
        "final replay must cover the full ladder exactly once in ascending order",
        [item["concurrency"] for item in final] == ladder,
    )
    _expect(
        failures,
        "optimization must perform at least one intermediate fit-set evaluation",
        bool(intermediate),
    )
    intermediate_concurrencies = {item["concurrency"] for item in intermediate}
    _expect(
        failures,
        "intermediate optimization evaluated a holdout concurrency",
        intermediate_concurrencies.isdisjoint(set(expected_holdout)),
    )
    _expect(
        failures,
        "intermediate optimization evaluated a concurrency outside the fit set",
        intermediate_concurrencies.issubset(set(expected_fit)),
    )
    for concurrency in expected_holdout:
        holdout_calls = sum(
            1 for item in invocations if item["concurrency"] == concurrency
        )
        _expect(
            failures,
            f"holdout concurrency {concurrency} must be replayed exactly twice "
            f"(baseline + frozen final), got {holdout_calls}",
            holdout_calls == 2,
        )
    _expect(
        failures,
        "optimization evaluations must stay within max_evaluations",
        1 <= report.evaluations <= max_evaluations,
    )
    return _check_result("holdout_isolation_no_leakage", failures)


def _check_simulated_label_and_monotonic_fit_invariants(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    script_path, log_path = _write_replay(work / "invariants")
    ladder = [1, 2, 4, 8]
    traces = {c: _make_trace(c, TRUTH_COST) for c in ladder}
    max_evaluations = 6
    report = calibrate_cost_model(
        traces,
        llm_server_dir=work,
        base_profile="measured-m5-q4-0.5b",
        base_cost=BASE_COST,
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        tunable_params=("decodeFlopsPerSecond", "prefillBaseMs"),
        max_evaluations=max_evaluations,
        replay_cmd=[sys.executable, str(script_path), str(log_path)],
    )

    _expect(
        failures,
        "report must preserve measured_source='measured'",
        report.measured_source == "measured" and bool(report.measured_source),
    )
    _expect(
        failures,
        "report must preserve simulated_source='llm_server'",
        report.simulated_source == "llm_server" and bool(report.simulated_source),
    )
    _expect(
        failures,
        "report provenance must remain measured",
        report.provenance.source == "measured",
    )
    _expect(
        failures,
        "after_parity must honestly label the override cost model version",
        report.after_parity.cost_model_version == "measured-m5-q4-0.5b+override",
    )
    _expect(
        failures,
        "before_parity must retain the base profile identity",
        report.before_parity.cost_model_version.startswith("measured-m5-q4-0.5b"),
    )
    for label, parity in (
        ("before_parity", report.before_parity),
        ("after_parity", report.after_parity),
    ):
        _expect(
            failures,
            f"{label} must contain every ladder concurrency",
            [step.concurrency for step in parity.steps] == ladder,
        )
        for step in parity.steps:
            snapshot = step.simulated_cb
            _expect(
                failures,
                f"{label} concurrency {step.concurrency} CB snapshot missing",
                snapshot is not None,
            )
            if snapshot is not None:
                _expect(
                    failures,
                    f"{label} concurrency {step.concurrency} CB snapshot must be simulated=True",
                    snapshot.simulated is True and bool(snapshot.cost_model_version),
                )
            fcfs = step.simulated_fcfs
            if fcfs is not None:
                _expect(
                    failures,
                    f"{label} concurrency {step.concurrency} FCFS snapshot must be simulated=True",
                    fcfs.simulated is True and bool(fcfs.cost_model_version),
                )

    _expect(
        failures,
        "fit MAPE must improve monotonically from before to after",
        report.after_score.fit_mape_pct < report.before_score.fit_mape_pct,
    )
    _expect(
        failures,
        "holdout MAPE must exist and improve on the frozen final evaluation",
        report.before_score.holdout_mape_pct is not None
        and report.after_score.holdout_mape_pct is not None
        and report.after_score.holdout_mape_pct < report.before_score.holdout_mape_pct,
    )
    _expect(
        failures,
        "evaluations count must stay within the configured budget",
        1 <= report.evaluations <= max_evaluations,
    )
    _expect(
        failures,
        "calibrated_cost must keep every base cost key",
        set(report.calibrated_cost) == set(report.base_cost),
    )
    _expect(
        failures,
        "calibrated_cost must differ from base_cost when fit improves",
        report.calibrated_cost != report.base_cost,
    )
    _expect(
        failures,
        "param_changes must cover tunable params in order",
        [change.name for change in report.param_changes]
        == ["decodeFlopsPerSecond", "prefillBaseMs"],
    )
    for change in report.param_changes:
        _expect(
            failures,
            f"param change {change.name} before value must match base_cost",
            change.before == report.base_cost.get(change.name),
        )
        _expect(
            failures,
            f"param change {change.name} after value must match calibrated_cost",
            change.after == report.calibrated_cost.get(change.name),
        )
        if change.before != 0.0:
            expected_rel = (change.after - change.before) / change.before * 100.0
            _expect(
                failures,
                f"param change {change.name} rel_change_pct must match values",
                change.rel_change_pct is not None
                and math.isclose(change.rel_change_pct, expected_rel, rel_tol=1e-9, abs_tol=1e-9),
            )

    snippet = report.ts_profile_snippet
    _expect(
        failures,
        "ts_profile_snippet must include calibrated profile id, provenance and limitations",
        report.calibrated_profile_id in snippet
        and "provenance" in snippet
        and "limitations" in snippet,
    )
    for key, value in report.calibrated_cost.items():
        _expect(
            failures,
            f"ts_profile_snippet must include calibrated cost key {key}",
            f"{key}:" in snippet and json.dumps(float(value)) in snippet,
        )
    _expect(
        failures,
        "passed must follow fit improvement when rules are not configured",
        report.passed
        is (report.after_score.fit_mape_pct <= report.before_score.fit_mape_pct),
    )
    _expect(
        failures,
        "final evaluation must have been replayed for every ladder step",
        log_path.is_file()
        and len(log_path.read_text(encoding="utf-8").splitlines()) >= 2 * len(ladder),
    )

    messy_id = 'id"with\\quote\nline'
    messy_label = 'label "x" \\ y\nz'
    messy_snippet = render_ts_cost_profile_snippet(
        messy_id,
        messy_label,
        {"decodeBaseMs": 1.0},
        provenance_device='device "quoted"',
        provenance_model="model\nline",
        provenance_runtime="runtime\tx",
        provenance_source="source\\path",
        limitations=('limitation "one"\nnext',),
    )
    _expect(
        failures,
        "ts_profile_snippet must escape quotes, backslashes and newlines",
        json.dumps(messy_id) in messy_snippet
        and json.dumps(messy_label) in messy_snippet
        and messy_id not in messy_snippet
        and messy_label not in messy_snippet
        and "limitation \\\"one\\\"\\nnext" in messy_snippet,
    )
    return _check_result("simulated_label_and_monotonic_fit_invariants", failures)


def _check_secret_redaction_audit(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    secrets = ["sk-v8b-audit-secret-4f9c2d", 'sk-"v8b\\secret-77']
    for index, secret in enumerate(secrets):
        script_path, log_path = _write_replay(work / f"redaction-{index}")
        traces = {c: _make_trace(c, TRUTH_COST, secret=secret) for c in (1, 2)}
        report = calibrate_cost_model(
            traces,
            llm_server_dir=work,
            base_profile=f"measured-{secret}",
            base_cost=BASE_COST,
            calibrated_profile_id=f"calibrated-{secret}",
            tunable_params=("decodeFlopsPerSecond",),
            max_evaluations=2,
            title=f"Audit {secret}",
            replay_cmd=[sys.executable, str(script_path), str(log_path)],
        )

        escaped_secret = json.dumps(secret)[1:-1]
        markdown = render_calibration_markdown(report, api_key=secret)
        _expect(
            failures,
            f"render_calibration_markdown leaked raw secret case {index}",
            secret not in markdown,
        )
        _expect(
            failures,
            f"render_calibration_markdown leaked escaped secret case {index}",
            escaped_secret not in markdown,
        )
        _expect(
            failures,
            f"render_calibration_markdown missing redaction marker case {index}",
            "***" in markdown,
        )

        out_dir = work / f"redaction-out-{index}"
        try:
            json_path, md_path = write_calibration_artifacts(
                report, out_dir, api_key=secret
            )
        except Exception as exc:
            failures.append(
                f"write_calibration_artifacts failed for secret case {index} "
                f"with {type(exc).__name__}"
            )
            continue
        _expect(
            failures,
            f"artifact names must be calibration.json and calibration.md for case {index}",
            json_path.name == "calibration.json" and md_path.name == "calibration.md",
        )
        json_text = json_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")
        for artifact_name, text in (("calibration.json", json_text), ("calibration.md", md_text)):
            _expect(
                failures,
                f"{artifact_name} leaked raw secret case {index}",
                secret not in text,
            )
            _expect(
                failures,
                f"{artifact_name} leaked escaped secret case {index}",
                escaped_secret not in text,
            )
            _expect(
                failures,
                f"{artifact_name} missing redaction marker case {index}",
                "***" in text,
            )
        try:
            loaded = CalibrationReport.from_dict(json.loads(json_text))
            _expect(
                failures,
                f"redacted calibration.json must round-trip for case {index}",
                loaded.measured_source == "measured"
                and loaded.simulated_source == "llm_server",
            )
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(
                f"redacted calibration.json failed round-trip for secret case {index} "
                f"with {type(exc).__name__}"
            )
    return _check_result("secret_redaction_audit", failures)


def _run_checks() -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="v8-calibrator-audit-") as temp_dir:
        work = Path(temp_dir)
        return [
            _check_invalid_cost_bounds_fail_closed(work),
            _check_holdout_isolation_no_leakage(work),
            _check_simulated_label_and_monotonic_fit_invariants(work),
            _check_secret_redaction_audit(work),
        ]


def _print_checks(payload: dict[str, Any], *, json_out: Path | None = None) -> None:
    print("V8B Cost Model Calibrator Adversarial Audit")
    print("=" * 44)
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
        prog="v8_calibration_audit.py",
        description="Run deterministic V8B calibrator adversarial audits.",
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
        detail = str(exc).replace("\n", " ").replace("\r", " ")
        print(f"v8-calibration-audit: error: {detail}", file=sys.stderr)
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
        detail = str(exc).replace("\n", " ").replace("\r", " ")
        print(
            f"v8-calibration-audit: error: {type(exc).__name__}: {detail}",
            file=sys.stderr,
        )
        return EXIT_RUNTIME_ERROR

    _print_checks(payload, json_out=args.json_out)
    return EXIT_OK if payload["passed"] else EXIT_CHECK_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
