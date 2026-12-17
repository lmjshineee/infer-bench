"""Unit and adversarial tests for the V8B llm_server cost model calibrator."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from infer_bench.calibrator import (
    ALLOWED_COST_KEYS,
    CALIBRATION_SCHEMA_VERSION,
    DEFAULT_OBJECTIVE_METRICS,
    DEFAULT_TUNABLE_PARAMS,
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

pytestmark = pytest.mark.v8_calibrator

REPO_ROOT = Path(__file__).resolve().parents[2]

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

_FAKE_REPLAY_SOURCE = r'''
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
'''.lstrip()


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
        scenario=f"unit-v8-c{concurrency}",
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
        scenario=f"unit-v8-c{concurrency}",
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


def _write_fake_replay(script_path: Path, log_path: Path) -> list[str]:
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(_FAKE_REPLAY_SOURCE, encoding="utf-8")
    return [sys.executable, str(script_path), str(log_path)]


def _sample_parity() -> ParityReport:
    return ParityReport(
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
                    ParityMetricDelta("e2e_p95_ms", 500.0, 510.0, 10.0, 2.0),
                ],
            ),
        ],
    )


def test_split_fit_holdout_concurrencies_rules() -> None:
    assert split_fit_holdout_concurrencies([16, 1, 8, 2, 4]) == ([1, 4, 16], [2, 8])
    assert split_fit_holdout_concurrencies([4, 1, 2]) == ([1, 2, 4], [])
    assert split_fit_holdout_concurrencies([4, 8, 1, 2]) == ([1, 4, 8], [2])
    assert split_fit_holdout_concurrencies([1, 2, 4, 8], holdout_concurrencies=[4]) == (
        [1, 2, 8],
        [4],
    )
    assert split_fit_holdout_concurrencies(
        [1, 2, 4, 8],
        holdout_concurrencies=[8, 2],
    ) == ([1, 4], [2, 8])
    assert split_fit_holdout_concurrencies(
        [1, 2, 4, 8],
        holdout_concurrencies=[],
    ) == ([1, 2, 4, 8], [])

    bad_ladders: list[Any] = [[], [1, 1], [0], [-3], [True], [1.5], "1,2"]
    for bad in bad_ladders:
        with pytest.raises(ValueError):
            split_fit_holdout_concurrencies(bad)

    for bad_holdout in ([32], [1, 2, 4], [2, 2], [0], [True], "2"):
        with pytest.raises(ValueError):
            split_fit_holdout_concurrencies(
                [1, 2, 4],
                holdout_concurrencies=bad_holdout,  # type: ignore[arg-type]
            )


def test_score_parity_report_math_and_fail_closed() -> None:
    parity = _sample_parity()
    score = score_parity_report(
        parity,
        concurrencies=[1, 4],
        objective_metrics=("output_tokens_per_sec", "ttft_p95_ms"),
    )
    assert score.fit_mape_pct == pytest.approx(10.0)
    assert score.max_abs_err_pct == pytest.approx(20.0)
    assert score.holdout_mape_pct is None

    all_steps = score_parity_report(
        parity,
        objective_metrics=("output_tokens_per_sec",),
    )
    assert all_steps.fit_mape_pct == pytest.approx(7.5)
    assert all_steps.max_abs_err_pct == pytest.approx(10.0)

    with pytest.raises(ValueError):
        score_parity_report(parity, concurrencies=[1], objective_metrics=("e2e_p95_ms",))
    with pytest.raises(ValueError):
        score_parity_report(parity, concurrencies=[1, 2])
    with pytest.raises(ValueError):
        score_parity_report(parity, objective_metrics=())
    with pytest.raises(ValueError):
        score_parity_report(parity, objective_metrics=("bogus",))
    with pytest.raises(ValueError):
        score_parity_report(parity, objective_metrics="output_tokens_per_sec")

    for bad_rel in (None, math.nan, math.inf, True):
        bad_parity = _sample_parity()
        bad_parity.steps[0].deltas[0] = ParityMetricDelta(
            "output_tokens_per_sec",
            200.0,
            220.0,
            20.0,
            bad_rel,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError):
            score_parity_report(
                bad_parity,
                concurrencies=[1],
                objective_metrics=("output_tokens_per_sec",),
            )

    empty_parity = _sample_parity()
    empty_parity.steps = []
    with pytest.raises(ValueError):
        score_parity_report(empty_parity)

    duplicate_parity = _sample_parity()
    duplicate_parity.steps.append(duplicate_parity.steps[0])
    with pytest.raises(ValueError):
        score_parity_report(duplicate_parity)

    with pytest.raises(ValueError):
        score_parity_report({"steps": []})  # type: ignore[arg-type]


def test_render_ts_cost_profile_snippet_escapes_and_validates() -> None:
    snippet = render_ts_cost_profile_snippet(
        'profile-"one"\\x',
        'Label\nwith "quotes" \\ and 中文',
        {"stepOverheadMs": 1.83, "decodeBaseMs": 2.67},
        provenance_device='Apple "M5"',
        provenance_model="Qwen\n0.5B",
        provenance_runtime="llama-server\tcpu",
        provenance_source='reports/"v8"\\calibration.md',
        limitations=('line "one"\nline two', "第二行"),
    )
    assert 'id: "profile-\\"one\\"\\\\x",' in snippet
    assert json.dumps('Label\nwith "quotes" \\ and 中文', ensure_ascii=False) in snippet
    assert "stepOverheadMs: 1.83," in snippet
    assert "decodeBaseMs: 2.67," in snippet
    assert "provenance: {" in snippet
    assert 'device: "Apple \\"M5\\"",' in snippet
    assert 'runtime: "llama-server\\tcpu",' in snippet
    assert 'source: "reports/\\"v8\\"\\\\calibration.md",' in snippet
    assert "limitations: [" in snippet
    assert '    "line \\"one\\"\\nline two",' in snippet
    assert snippet.endswith("}")

    no_limitations = render_ts_cost_profile_snippet(
        "p",
        "l",
        {"decodeBaseMs": 1.0},
    )
    assert "limitations: []," in no_limitations

    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"unknown": 1.0})
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": -1.0})
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": math.nan})
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": True})
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"decodeFlopsPerSecond": 1e12})
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet("id", "label", {"decodeBaseMs": 1.0}, limitations="x")
    with pytest.raises(ValueError):
        render_ts_cost_profile_snippet(
            123,  # type: ignore[arg-type]
            "label",
            {"decodeBaseMs": 1.0},
        )


def test_public_constants_match_contract() -> None:
    assert CALIBRATION_SCHEMA_VERSION == "1.0"
    assert set(ALLOWED_COST_KEYS) == {
        "stepOverheadMs",
        "prefillBaseMs",
        "prefillMsPerToken",
        "prefillMsPerAttentionPair",
        "decodeBaseMs",
        "decodeMsPerRequest",
        "decodeMsPerContextToken",
        "decodeFlopsPerRequest",
        "decodeFlopsPerSecond",
    }
    assert DEFAULT_OBJECTIVE_METRICS == (
        "output_tokens_per_sec",
        "ttft_p95_ms",
        "tpot_p50_ms",
        "e2e_p95_ms",
    )
    assert DEFAULT_TUNABLE_PARAMS == (
        "decodeFlopsPerSecond",
        "decodeMsPerRequest",
        "decodeBaseMs",
        "prefillBaseMs",
        "prefillMsPerToken",
        "stepOverheadMs",
    )


def test_calibrate_cost_model_converges_without_holdout_leakage(tmp_path: Path) -> None:
    traces = {c: _make_trace(c, TRUTH_COST) for c in (1, 2, 4, 8, 16)}
    log_path = tmp_path / "calls.jsonl"
    replay_cmd = _write_fake_replay(tmp_path / "fake_replay.py", log_path)
    max_evaluations = 40

    report = calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        base_profile="measured-m5-q4-0.5b",
        base_cost=BASE_COST,
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        tunable_params=(
            "decodeFlopsPerSecond",
            "decodeMsPerRequest",
            "decodeBaseMs",
            "prefillBaseMs",
        ),
        max_evaluations=max_evaluations,
        rules=ParityRules(
            max_throughput_err_pct=15.0,
            max_ttft_p95_err_pct=15.0,
            max_tpot_p50_err_pct=15.0,
            max_e2e_p95_err_pct=15.0,
        ),
        title="V8 Unit Calibration",
        replay_cmd=replay_cmd,
    )

    assert report.schema_version == "1.0"
    assert report.fit_concurrencies == [1, 4, 16]
    assert report.holdout_concurrencies == [2, 8]
    assert report.objective_metrics == list(DEFAULT_OBJECTIVE_METRICS)
    assert report.measured_source == "measured"
    assert report.simulated_source == "llm_server"
    assert report.before_parity.cost_model_version.startswith("measured-m5-q4-0.5b")
    assert report.after_parity.cost_model_version == "measured-m5-q4-0.5b+override"
    assert report.before_score.fit_mape_pct > report.after_score.fit_mape_pct
    assert report.before_score.holdout_mape_pct is not None
    assert report.after_score.holdout_mape_pct is not None
    assert report.after_score.fit_mape_pct < 5.0
    assert report.after_score.holdout_mape_pct < 5.0
    assert report.after_score.holdout_mape_pct < report.before_score.holdout_mape_pct
    assert 1 <= report.evaluations <= max_evaluations
    assert report.passed is True
    assert report.failures == []
    assert "measured-m5-q4-0.5b-v2" in report.ts_profile_snippet
    assert "provenance" in report.ts_profile_snippet
    assert "limitations" in report.ts_profile_snippet
    assert [change.name for change in report.param_changes] == [
        "decodeFlopsPerSecond",
        "decodeMsPerRequest",
        "decodeBaseMs",
        "prefillBaseMs",
    ]
    assert set(report.base_cost) == set(report.calibrated_cost) == set(BASE_COST)

    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    intermediate = invocations[5:-5]
    assert intermediate
    assert {item["concurrency"] for item in intermediate}.issubset({1, 4, 16})
    for concurrency in (2, 8):
        assert sum(
            1 for item in invocations if item["concurrency"] == concurrency
        ) == 2


def test_calibrate_cost_model_budget_and_small_ladder(tmp_path: Path) -> None:
    traces = {c: _make_trace(c, TRUTH_COST) for c in (1, 2, 4)}
    log_path = tmp_path / "budget.jsonl"
    replay_cmd = _write_fake_replay(tmp_path / "fake_replay.py", log_path)
    report = calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        base_cost=BASE_COST,
        tunable_params=("decodeFlopsPerSecond", "prefillBaseMs"),
        max_evaluations=2,
        replay_cmd=replay_cmd,
    )
    assert report.fit_concurrencies == [1, 2, 4]
    assert report.holdout_concurrencies == []
    assert report.before_score.holdout_mape_pct is None
    assert report.after_score.holdout_mape_pct is None
    assert 1 <= report.evaluations <= 2
    assert report.after_score.fit_mape_pct < report.before_score.fit_mape_pct
    assert report.passed is True
    invocations = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(invocations) <= 3 * 2 + 2 * len(traces)


def test_calibrate_cost_model_rules_gate_controls_passed(tmp_path: Path) -> None:
    traces = {c: _make_trace(c, TRUTH_COST) for c in (1, 2, 4)}
    log_path = tmp_path / "rules.jsonl"
    replay_cmd = _write_fake_replay(tmp_path / "fake_replay.py", log_path)
    kwargs: dict[str, Any] = {
        "llm_server_dir": tmp_path,
        "base_cost": BASE_COST,
        "tunable_params": ("decodeFlopsPerSecond",),
        "max_evaluations": 2,
        "replay_cmd": replay_cmd,
    }
    strict = calibrate_cost_model(
        traces,
        rules=ParityRules(
            max_makespan_err_pct=0.0001,
            max_throughput_err_pct=0.0001,
            max_ttft_p95_err_pct=0.0001,
            max_tpot_p50_err_pct=0.0001,
            max_e2e_p95_err_pct=0.0001,
        ),
        **kwargs,
    )
    assert strict.passed is False
    assert strict.after_parity.passed is False
    assert strict.failures == strict.after_parity.failures
    assert strict.failures

    loose = calibrate_cost_model(
        traces,
        rules=ParityRules(max_throughput_err_pct=1000.0),
        **kwargs,
    )
    assert loose.after_parity.passed is True
    assert loose.passed is True

    rejected_log = tmp_path / "rejected.jsonl"
    rejected_cmd = _write_fake_replay(tmp_path / "fake_replay_rejected.py", rejected_log)
    with pytest.raises(ValueError):
        calibrate_cost_model(
            traces,
            llm_server_dir=tmp_path,
            base_cost=BASE_COST,
            rules=ParityRules(max_ttft_p95_err_pct=-1.0),
            replay_cmd=rejected_cmd,
        )
    assert not rejected_log.exists()


def test_calibrate_cost_model_fail_closed_inputs_do_not_invoke_replay(
    tmp_path: Path,
) -> None:
    traces = {c: _make_trace(c, TRUTH_COST) for c in (1, 2, 4, 8)}
    log_path = tmp_path / "should_not_exist.jsonl"
    replay_cmd = _write_fake_replay(tmp_path / "fake_replay.py", log_path)

    def run(**overrides: Any) -> CalibrationReport:
        step_traces = overrides.pop("traces", traces)
        kwargs: dict[str, Any] = {
            "llm_server_dir": tmp_path,
            "base_profile": "measured-m5-q4-0.5b",
            "base_cost": dict(BASE_COST),
            "calibrated_profile_id": "calibrated-v8",
            "tunable_params": ("decodeFlopsPerSecond", "prefillBaseMs"),
            "max_evaluations": 4,
            "replay_cmd": replay_cmd,
        }
        kwargs.update(overrides)
        return calibrate_cost_model(step_traces, **kwargs)

    bad_costs: list[dict[str, Any]] = [
        {**BASE_COST, "unknownField": 1.0},
        {**BASE_COST, "decodeBaseMs": -1.0},
        {**BASE_COST, "prefillMsPerToken": 0.0},
        {**BASE_COST, "decodeMsPerRequest": 0.0},
        {**BASE_COST, "decodeFlopsPerSecond": 0.0},
        {**BASE_COST, "decodeBaseMs": math.nan},
        {**BASE_COST, "decodeBaseMs": math.inf},
        {**BASE_COST, "decodeBaseMs": True},
    ]
    unpaired = dict(BASE_COST)
    unpaired.pop("decodeFlopsPerRequest")
    bad_costs.append(unpaired)

    cases: list[tuple[str, dict[str, Any]]] = [
        ("base_cost not a mapping", {"base_cost": []}),
        ("empty tunable_params", {"tunable_params": ()}),
        ("duplicate tunable_params", {"tunable_params": ("decodeBaseMs", "decodeBaseMs")}),
        ("unknown tunable param", {"tunable_params": ("unknownParam",)}),
        (
            "tunable absent from base_cost",
            {
                "base_cost": {k: v for k, v in BASE_COST.items() if k != "stepOverheadMs"},
                "tunable_params": ("stepOverheadMs",),
            },
        ),
        ("string tunable_params", {"tunable_params": "decodeBaseMs"}),
        ("zero max_evaluations", {"max_evaluations": 0}),
        ("bool max_evaluations", {"max_evaluations": True}),
        ("float max_evaluations", {"max_evaluations": 4.5}),
        ("empty base_profile", {"base_profile": ""}),
        ("whitespace base_profile", {"base_profile": "   "}),
        ("empty calibrated_profile_id", {"calibrated_profile_id": "\t"}),
        ("empty traces", {"traces": {}}),
        ("zero concurrency key", {"traces": {0: traces[1]}}),
        ("bool concurrency key", {"traces": {True: traces[1]}}),
        ("non-trace value", {"traces": {1: {"report": None}}}),
        ("invalid rules", {"rules": ParityRules(max_throughput_err_pct=-0.1)}),
        ("NaN rules", {"rules": ParityRules(max_throughput_err_pct=math.nan)}),
        ("zero max_batch_size", {"max_batch_size": 0}),
        (
            "max_num_batched_tokens below max_batch_size",
            {"max_batch_size": 16, "max_num_batched_tokens": 8},
        ),
        ("zero prefill_chunk_size", {"prefill_chunk_size": 0}),
        ("zero kv_blocks", {"kv_blocks": 0}),
        ("zero block_size", {"block_size": 0}),
        ("zero timeout_s", {"timeout_s": 0.0}),
        ("NaN timeout_s", {"timeout_s": math.nan}),
        ("empty objective_metrics", {"objective_metrics": ()}),
        ("unknown objective_metric", {"objective_metrics": ("bogus",)}),
        ("invalid holdout not subset", {"holdout_concurrencies": [32]}),
        ("invalid holdout all", {"holdout_concurrencies": [1, 2, 4, 8]}),
    ]
    for _label, overrides in cases:
        with pytest.raises(ValueError, match=r".+"):
            run(**overrides)
    for bad_cost in bad_costs:
        with pytest.raises(ValueError, match=r".+"):
            run(base_cost=bad_cost)
    assert not log_path.exists()


def test_render_markdown_and_write_artifacts_redact_and_roundtrip(tmp_path: Path) -> None:
    secret = 'sk-"v8b\\unit-secret-77'
    traces = {c: _make_trace(c, TRUTH_COST, secret=secret) for c in (1, 2)}
    log_path = tmp_path / "redact.jsonl"
    replay_cmd = _write_fake_replay(tmp_path / "fake_replay.py", log_path)
    report = calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        base_profile=f"measured-{secret}",
        base_cost=BASE_COST,
        calibrated_profile_id=f"calibrated-{secret}",
        tunable_params=("decodeFlopsPerSecond",),
        max_evaluations=2,
        title=f"Calibration {secret} | pipe\nnewline",
        replay_cmd=replay_cmd,
    )
    escaped_secret = json.dumps(secret)[1:-1]

    markdown = render_calibration_markdown(report, api_key=secret)
    assert secret not in markdown
    assert escaped_secret not in markdown
    assert "***" in markdown
    for expected in (
        "MEASURED",
        "SIMULATED",
        "fit_mape_pct",
        "holdout_mape_pct",
        "max_abs_err_pct",
        "Fit concurrencies",
        "Holdout concurrencies",
        "Parameter Changes",
        "TypeScript CostProfile Snippet",
        "decodeFlopsPerSecond",
        "PASS",
        "## Failures",
        "## Notes",
    ):
        assert expected in markdown

    out_dir = tmp_path / "nested" / "calibration-out"
    json_path, md_path = write_calibration_artifacts(report, out_dir, api_key=secret)
    assert json_path == out_dir / "calibration.json"
    assert md_path == out_dir / "calibration.md"
    assert json_path.is_file() and md_path.is_file()
    json_text = json_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    for text in (json_text, md_text):
        assert secret not in text
        assert escaped_secret not in text
        assert "***" in text
    loaded = CalibrationReport.from_dict(json.loads(json_text))
    assert "***" in loaded.calibrated_profile_id
    assert loaded.measured_source == "measured"
    assert loaded.simulated_source == "llm_server"
    assert loaded.fit_concurrencies == [1, 2]
    assert loaded.holdout_concurrencies == []

    with pytest.raises(ValueError):
        write_calibration_artifacts(
            {"not": "a report"},  # type: ignore[arg-type]
            tmp_path / "bad",
        )


def test_audit_script_argument_error_is_single_line_without_traceback() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "v8_calibration_audit.py"),
            "--not-a-real-option",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 1
    stderr_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    assert "Traceback" not in proc.stderr
    assert "not-a-real-option" in proc.stderr or "unrecognized" in proc.stderr
