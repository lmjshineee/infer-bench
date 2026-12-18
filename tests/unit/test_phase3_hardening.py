"""Regression tests for Phase 3 correctness polish, CLI workflow & CI hardening."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from infer_bench import (
    __version__,
    calibrator,
    cli,
    dashboard,
    dataset,
    engines,
    ladder_runner,
    sim_bridge,
    suite,
)
from infer_bench.mock_server import _MAX_PREFIX_CACHE_ENTRIES, MockSSEServer
from infer_bench.profiles import TargetProfile, save_profile
from infer_bench.real_target import probe_target, write_trace
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    CompareRules,
    DatasetSample,
    EngineInfo,
    LadderManifest,
    LadderStepEntry,
    LatencyStats,
    MockConfig,
    ParityRules,
    ParityStepComparison,
    RequestTraceRecord,
    SuiteCaseConfig,
    SuiteCaseResult,
    SuiteConfig,
    SuiteReport,
    TraceProvenance,
)


def _stats(value: float, *, p50: float | None = None) -> LatencyStats:
    return LatencyStats(
        count=2,
        mean=value,
        p50=value if p50 is None else p50,
        p95=value,
        p99=value,
        min=value * 0.9,
        max=value * 1.1,
    )


def _report(
    *,
    scenario: str = "demo",
    target_url: str = "http://127.0.0.1:8080",
    ttft: float = 20.0,
    itl: float = 5.0,
    throughput: float = 100.0,
    error_rate: float = 0.0,
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario,
        target_url=target_url,
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=error_rate,
        duration_s=1.0,
        rps=4.0,
        output_tokens_per_sec=throughput,
        ttft_ms=_stats(ttft),
        itl_ms=_stats(itl),
        e2e_ms=_stats(ttft + 4 * itl),
        errors={},
    )


def _write_scenario(path: Path, *, num_requests: int = 2) -> Path:
    path.write_text(
        "\n".join(
            [
                "name: phase3-demo",
                "model: mock-llm",
                f"num_requests: {num_requests}",
                "max_concurrency: 1",
                "prompt_chars: 32",
                "max_tokens: 3",
                "timeout_s: 5.0",
                "seed: 42",
                "warmup_requests: 0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _trace_for_concurrency(concurrency: int, *, tok_s: float, ttft_p95: float) -> BenchmarkTrace:
    report = BenchmarkReport(
        scenario=f"c{concurrency}",
        target_url="http://127.0.0.1:8080",
        total_requests=2,
        completed_requests=2,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.5,
        rps=4.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=LatencyStats(
            count=2,
            mean=ttft_p95 * 0.9,
            p50=ttft_p95 * 0.85,
            p95=ttft_p95,
            p99=ttft_p95,
            min=ttft_p95 * 0.8,
            max=ttft_p95,
        ),
        itl_ms=_stats(2.0),
        e2e_ms=LatencyStats(
            count=2,
            mean=ttft_p95 + 10.0,
            p50=ttft_p95 + 9.0,
            p95=ttft_p95 + 12.0,
            p99=ttft_p95 + 12.0,
            min=ttft_p95 + 8.0,
            max=ttft_p95 + 12.0,
        ),
        errors={},
    )
    requests = [
        RequestTraceRecord(
            request_id=f"c{concurrency}-r{i}",
            arrival_offset_ms=0.0,
            ok=True,
            status_code=200,
            prompt_tokens=16,
            output_tokens=4,
            ttft_ms=ttft_p95 * 0.85,
            tpot_ms=2.5,
            e2e_ms=ttft_p95 + 10.0,
        )
        for i in range(2)
    ]
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=f"c{concurrency}",
        target_url="http://127.0.0.1:8080",
        provenance=TraceProvenance(model="mock-llm", runtime="openai-compatible"),
        report=report,
        requests=requests,
    )


# --------------------------------------------------------------------------- calibrator


def test_calibrator_checks_monotonicity_when_parity_rules_all_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_script = tmp_path / "replay_worse.py"
    replay_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "payload = json.load(sys.stdin)",
                "cost = payload.get('engine', {}).get('cost', {})",
                "base_prof = payload.get('profile', 'base')",
                "version = f'{base_prof}+override' if cost else base_prof",
                "reqs = payload['requests']",
                "decode_base = float(cost.get('decodeBaseMs', 1.0))",
                "err = 10.0 + abs(decode_base - 1.0) * 5.0",
                "tok_s = 100.0 + err",
                "summary = {",
                "  'simulated': True,",
                "  'totalRequests': len(reqs),",
                "  'completedRequests': len(reqs),",
                "  'makespanMs': 500.0,",
                "  'throughputRequestsPerSecond': 4.0,",
                "  'throughputOutputTokensPerSecond': tok_s,",
                "  'ttftMs': {'p50': 17.0, 'p95': 20.0},",
                "  'tpotMs': {'p50': 2.5, 'p95': 3.0},",
                "  'e2eMs': {'p95': 32.0},",
                "}",
                "scheds = payload.get('schedulers', ['continuous-batching'])",
                "print(json.dumps({",
                "  'schemaVersion': '1.0',",
                "  'simulated': True,",
                "  'costModelVersion': version,",
                "  'runs': [{'strategy': s, 'summary': summary} for s in scheds],",
                "}))",
            ]
        ),
        encoding="utf-8",
    )
    traces = {
        1: _trace_for_concurrency(1, tok_s=100.0, ttft_p95=20.0),
        2: _trace_for_concurrency(2, tok_s=100.0, ttft_p95=20.0),
    }
    base_cost = {
        "stepOverheadMs": 0.0,
        "prefillBaseMs": 1.0,
        "prefillMsPerToken": 0.01,
        "decodeBaseMs": 1.0,
        "decodeMsPerRequest": 0.1,
    }
    report = calibrator.calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        replay_cmd=[sys.executable, str(replay_script)],
        base_cost=base_cost,
        holdout_concurrencies=[2],
        tunable_params=["decodeBaseMs"],
        objective_metrics=["output_tokens_per_sec"],
        max_evaluations=6,
        rules=ParityRules(),
    )
    assert report.passed is True
    assert report.after_score.fit_mape_pct <= report.before_score.fit_mape_pct

    # Force a degraded post-optimization cost and confirm all-None ParityRules fails closed.
    worse_cost = dict(base_cost)
    worse_cost["decodeBaseMs"] = 10.0
    monkeypatch.setattr(
        calibrator,
        "_optimize_fit_cost",
        lambda *_args, **_kwargs: (worse_cost, report.before_score, 1),
    )
    degraded = calibrator.calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        replay_cmd=[sys.executable, str(replay_script)],
        base_cost=base_cost,
        holdout_concurrencies=[2],
        tunable_params=["decodeBaseMs"],
        objective_metrics=["output_tokens_per_sec"],
        max_evaluations=6,
        rules=ParityRules(),
    )
    assert degraded.after_score.fit_mape_pct > degraded.before_score.fit_mape_pct
    assert degraded.passed is False


def test_calibrator_zero_start_parameter_refines_small_positive_value(tmp_path: Path) -> None:
    replay_script = tmp_path / "replay_zero_param.py"
    replay_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "payload = json.load(sys.stdin)",
                "cost = payload.get('engine', {}).get('cost', {})",
                "base_prof = payload.get('profile', 'base')",
                "version = f'{base_prof}+override' if cost else base_prof",
                "reqs = payload['requests']",
                "decode_base = float(cost.get('decodeBaseMs', 0.0))",
                "target = 0.005",
                "tok_s = 100.0 + abs(decode_base - target) * 2000.0",
                "summary = {",
                "  'simulated': True,",
                "  'totalRequests': len(reqs),",
                "  'completedRequests': len(reqs),",
                "  'makespanMs': 500.0,",
                "  'throughputRequestsPerSecond': 4.0,",
                "  'throughputOutputTokensPerSecond': tok_s,",
                "  'ttftMs': {'p50': 17.0, 'p95': 20.0},",
                "  'tpotMs': {'p50': 2.5, 'p95': 3.0},",
                "  'e2eMs': {'p95': 32.0},",
                "}",
                "scheds = payload.get('schedulers', ['continuous-batching'])",
                "print(json.dumps({",
                "  'schemaVersion': '1.0',",
                "  'simulated': True,",
                "  'costModelVersion': version,",
                "  'runs': [{'strategy': s, 'summary': summary} for s in scheds],",
                "}))",
            ]
        ),
        encoding="utf-8",
    )
    traces = {
        1: _trace_for_concurrency(1, tok_s=100.0, ttft_p95=20.0),
        2: _trace_for_concurrency(2, tok_s=100.0, ttft_p95=20.0),
    }
    base_cost = {
        "stepOverheadMs": 0.0,
        "prefillBaseMs": 1.0,
        "prefillMsPerToken": 0.01,
        "decodeBaseMs": 0.0,
        "decodeMsPerRequest": 0.1,
    }
    report = calibrator.calibrate_cost_model(
        traces,
        llm_server_dir=tmp_path,
        replay_cmd=[sys.executable, str(replay_script)],
        base_cost=base_cost,
        holdout_concurrencies=[2],
        tunable_params=["decodeBaseMs"],
        objective_metrics=["output_tokens_per_sec"],
        max_evaluations=30,
        rules=ParityRules(),
    )
    assert report.calibrated_cost["decodeBaseMs"] == pytest.approx(0.005, rel=0.05)
    assert report.after_score.fit_mape_pct < 0.5


# --------------------------------------------------------------------------- sim_bridge


def test_sim_bridge_validates_cost_bounds_scheduler_override_and_peak(tmp_path: Path) -> None:
    reqs = [{"id": "c1-r0", "arrivalMs": 0.0, "promptTokens": 8, "maxOutputTokens": 4}]
    dummy_script = tmp_path / "dummy_replay.py"
    dummy_script.write_text("print('{}')\n", encoding="utf-8")

    # Positive keys must be > 0; non-negative keys must be >= 0.
    pos_keys = (
        "prefillMsPerToken",
        "decodeMsPerRequest",
        "decodeFlopsPerRequest",
        "decodeFlopsPerSecond",
    )
    for key in pos_keys:
        with pytest.raises(ValueError, match="> 0"):
            sim_bridge.run_llm_server_replay(
                reqs,
                llm_server_dir=tmp_path,
                replay_cmd=[sys.executable, str(dummy_script)],
                cost_overrides={key: 0.0},
            )
    with pytest.raises(ValueError, match=">= 0"):
        sim_bridge.run_llm_server_replay(
            reqs,
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, str(dummy_script)],
            cost_overrides={"decodeBaseMs": -0.1},
        )

    # Missing "+override" in costModelVersion when overrides are provided -> fail closed.
    no_override_script = tmp_path / "no_override.py"
    no_override_script.write_text(
        "\n".join(
            [
                "import json",
                "summary = {'simulated': True, 'totalRequests': 1, 'completedRequests': 1, "
                "'makespanMs': 10.0, 'throughputRequestsPerSecond': 1.0, "
                "'throughputOutputTokensPerSecond': 10.0, 'ttftMs': {'p50': 5.0, 'p95': 6.0}, "
                "'tpotMs': {'p50': 2.0}, 'e2eMs': {'p95': 10.0}}",
                "print(json.dumps({'simulated': True, 'costModelVersion': 'plain-profile', "
                "'runs': [{'strategy': 'continuous-batching', 'summary': summary}]}))",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cost overrides"):
        sim_bridge.run_llm_server_replay(
            reqs,
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, str(no_override_script)],
            cost_overrides={"decodeBaseMs": 2.0},
        )

    # Unrequested scheduler in replay runs -> fail closed.
    unrequested_sched_script = tmp_path / "unrequested_sched.py"
    unrequested_sched_script.write_text(
        "\n".join(
            [
                "import json",
                "summary = {'simulated': True, 'totalRequests': 1, 'completedRequests': 1, "
                "'makespanMs': 10.0, 'throughputRequestsPerSecond': 1.0, "
                "'throughputOutputTokensPerSecond': 10.0, 'ttftMs': {'p50': 5.0, 'p95': 6.0}, "
                "'tpotMs': {'p50': 2.0}, 'e2eMs': {'p95': 10.0}}",
                "print(json.dumps({'simulated': True, 'costModelVersion': 'p+override', "
                "'runs': [{'strategy': 'fcfs', 'summary': summary}]}))",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unrequested scheduler"):
        sim_bridge.run_llm_server_replay(
            reqs,
            llm_server_dir=tmp_path,
            replay_cmd=[sys.executable, str(unrequested_sched_script)],
            schedulers=("continuous-batching",),
        )

    # _peak_concurrency ignores non-finite and <= 0 values.
    from infer_bench.schemas import SimSummarySnapshot

    zero_step = ParityStepComparison(
        concurrency=1,
        measured_rps=0.0,
        measured_tok_s=0.0,
        measured_ttft_p50_ms=5.0,
        measured_ttft_p95_ms=5.0,
        measured_tpot_p50_ms=1.0,
        measured_e2e_p95_ms=10.0,
        simulated_cb=SimSummarySnapshot(
            strategy="continuous-batching",
            simulated=True,
            cost_model_version="p",
            total_requests=1,
            completed_requests=1,
            makespan_ms=10.0,
            rps=1.0,
            output_tokens_per_sec=math.nan,
            ttft_p50_ms=5.0,
            ttft_p95_ms=5.0,
            tpot_p50_ms=1.0,
            tpot_p95_ms=1.2,
            e2e_p95_ms=10.0,
        ),
    )
    assert sim_bridge._peak_concurrency([zero_step], lambda s: s.measured_tok_s) is None
    assert (
        sim_bridge._peak_concurrency(
            [zero_step],
            lambda s: s.simulated_cb.output_tokens_per_sec if s.simulated_cb else 0.0,
        )
        is None
    )
    pos_step = ParityStepComparison(
        concurrency=4,
        measured_rps=2.0,
        measured_tok_s=42.0,
        measured_ttft_p50_ms=5.0,
        measured_ttft_p95_ms=5.0,
        measured_tpot_p50_ms=1.0,
        measured_e2e_p95_ms=10.0,
        simulated_cb=SimSummarySnapshot(
            strategy="continuous-batching",
            simulated=True,
            cost_model_version="p",
            total_requests=1,
            completed_requests=1,
            makespan_ms=10.0,
            rps=2.0,
            output_tokens_per_sec=40.0,
            ttft_p50_ms=5.0,
            ttft_p95_ms=5.0,
            tpot_p50_ms=1.0,
            tpot_p95_ms=1.2,
            e2e_p95_ms=10.0,
        ),
    )
    assert (
        sim_bridge._peak_concurrency(
            [zero_step, pos_step],
            lambda s: s.simulated_cb.output_tokens_per_sec if s.simulated_cb else 0.0,
        )
        == 4
    )


# --------------------------------------------------------------------------- suite & engines


def test_suite_discards_warmup_round_failure_and_engines_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario_path = _write_scenario(tmp_path / "mini.yaml")
    out_dir = tmp_path / "suite-out"
    config = SuiteConfig(
        name="warmup-isolation",
        target="http://127.0.0.1:9999",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario_path)),),
        rounds=3,
        warmup_rounds=1,
        rules=CompareRules(max_error_rate=0.05),
    )
    monkeypatch.setattr(
        suite,
        "resolve_engine",
        lambda name, *, mode: EngineInfo(name=name, available=True),
    )

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        output = Path(out_path)
        round_number = int(output.stem.rsplit("_", 1)[1])
        if round_number == 1:
            raise RuntimeError("transient warmup failure")
        rep = _report(ttft=round_number * 10.0)
        output.write_text(json.dumps(rep.to_dict()), encoding="utf-8")
        return rep

    monkeypatch.setattr(suite, "run_with_engine", fake_run)
    suite_report = suite.run_suite(config, out_dir=out_dir)
    assert suite_report.passed is True
    cell = suite_report.results[0]
    assert cell.passed is True
    assert cell.failures == []
    assert cell.median_report is not None
    assert cell.median_report.ttft_ms is not None
    assert cell.median_report.ttft_ms.p95 == pytest.approx(25.0)

    # engines.run_with_engine converts subprocess.TimeoutExpired to redacted EngineExecutionError.
    secret = "sk-timeout-secret-xyz"
    monkeypatch.setattr(
        engines.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(cmd="fake", timeout=60.0)
        ),
    )
    with pytest.raises(engines.EngineExecutionError, match="timed out"):
        engines.run_with_engine(
            EngineInfo(name="rust", available=True, executable="/bin/true"),
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "rust_out.json",
            api_key=secret,
        )


def test_cli_suite_forwards_profile_headers_and_normalizes_yaml_v1_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    save_profile(
        TargetProfile(
            name="team",
            target="http://127.0.0.1:8080/v1/",
            api_key="sk-suite-profile-key",
            extra_headers={"X-Org": "perf-lab"},
        )
    )
    scenario_path = _write_scenario(tmp_path / "mini.yaml")
    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: header-suite",
                "target: http://127.0.0.1:8080/v1",
                "engines: [python]",
                "rounds: 1",
                "cases:",
                f"  - name: c1\n    scenario: {scenario_path}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    seen: list[tuple[str, dict[str, str]]] = []

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        loaded = suite.load_scenario(scenario_path)
        seen.append((target_url, dict(loaded.extra_headers)))
        rep = _report(target_url=target_url)
        Path(out_path).write_text(json.dumps(rep.to_dict()), encoding="utf-8")
        return rep

    monkeypatch.setattr(suite, "run_with_engine", fake_run)
    code = cli.main(
        [
            "suite",
            "--config",
            str(suite_yaml),
            "--profile",
            "team",
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert seen == [("http://127.0.0.1:8080", {"X-Org": "perf-lab"})]


# --------------------------------------------------------------------------- ladder & dataset


def test_ladder_runner_and_dataset_validation(tmp_path: Path) -> None:
    empty_manifest = LadderManifest(
        schema_version=ladder_runner.LADDER_SCHEMA_VERSION,
        scenario="empty",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1],
        provenance=TraceProvenance(model="m"),
        steps=[],
    )
    empty_path = ladder_runner.write_ladder_manifest(empty_manifest, tmp_path / "empty.json")
    with pytest.raises(ValueError, match="no ladder steps"):
        ladder_runner.load_ladder_traces(empty_path)

    t1 = _trace_for_concurrency(1, tok_s=10.0, ttft_p95=5.0)
    write_trace(t1, tmp_path / "steps" / "c1_trace.json")
    mismatch_manifest = LadderManifest(
        schema_version=ladder_runner.LADDER_SCHEMA_VERSION,
        scenario="mismatch",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 2],
        provenance=TraceProvenance(model="m"),
        steps=[LadderStepEntry(concurrency=1, trace_path="steps/c1_trace.json")],
    )
    mismatch_path = ladder_runner.write_ladder_manifest(
        mismatch_manifest, tmp_path / "mismatch.json"
    )
    with pytest.raises(ValueError, match="do not match"):
        ladder_runner.load_ladder_traces(mismatch_path)

    # dataset.sample_dataset preserves custom buckets on unchanged prompts
    samples = [
        DatasetSample(
            sample_id="s1",
            prompt="hello world",
            system_prompt=None,
            source_format="prompt",
            char_len=11,
            bucket="medium",
        )
    ]
    unchanged = dataset.sample_dataset(samples, count=1, seed=1, shared_prefix_ratio=0.0)
    assert unchanged[0].bucket == "medium"

    prefixed = dataset.sample_dataset(
        samples,
        count=1,
        seed=1,
        shared_prefix_ratio=1.0,
        shared_prefix="PREFIX:" * 3,
        short_max=20,
        medium_max=40,
    )
    assert prefixed[0].bucket == "medium"

    split = dataset.extract_reasoning_split(
        [{"choices": [{"delta": {"reasoning_content": "", "reasoning": "step1", "content": "ok"}}]}]
    )
    assert split.reasoning_text == "step1"
    assert split.reasoning_chunks == 1
    assert split.content_text == "ok"


# --------------------------------------------------------------------------- mock & dashboard


async def test_mock_server_validation_cache_cap_and_probe_endpoints() -> None:
    with pytest.raises(ValueError, match="port"):
        MockSSEServer(MockConfig(port=70000))
    with pytest.raises(ValueError, match="fail_rate"):
        MockSSEServer(MockConfig(fail_rate=1.5))
    with pytest.raises(ValueError, match="ttft_ms"):
        MockSSEServer(MockConfig(ttft_ms=-1.0))
    with pytest.raises(ValueError, match="default_output_tokens"):
        MockSSEServer(MockConfig(default_output_tokens=0))
    with pytest.raises(ValueError, match="disconnect_after_tokens"):
        MockSSEServer(MockConfig(disconnect_after_tokens=-1))

    # Allowed edge configs: prefix_len=0, disconnect_after_tokens=0.
    srv = MockSSEServer(MockConfig(port=0, ttft_ms=1.0, itl_ms=1.0, prefix_len=0))
    srv._seen_prefixes = {f"p{i}" for i in range(_MAX_PREFIX_CACHE_ENTRIES)}
    srv.config = MockConfig(port=0, ttft_ms=10.0, itl_ms=1.0, prefix_len=16)
    assert srv._resolve_effective_ttft("new-unique-prefix") == 10.0
    assert len(srv._seen_prefixes) == _MAX_PREFIX_CACHE_ENTRIES

    async with MockSSEServer(MockConfig(port=0, ttft_ms=1.0, itl_ms=1.0)) as live:
        info = await probe_target(live.base_url, timeout_s=5.0)
        assert info.healthy is True
        assert info.models == ["mock-llm"]


def test_dashboard_zero_bar_and_compare_failures_fallback() -> None:
    svg = dashboard._bar_chart_svg(
        chart_title="Metrics",
        categories=["case"],
        groups=["eng"],
        values={("case", "eng"): 0.0},
    )
    assert ">0.0<" in svg

    base = _report()
    cand = _report(ttft=50.0)
    from infer_bench.compare import compare_reports

    comp = compare_reports(base, cand, CompareRules(max_ttft_p95_pct=5.0))
    rep = SuiteReport(
        name="suite",
        target_url="http://127.0.0.1:8080",
        engines=["python"],
        rounds=1,
        warmup_rounds=0,
        passed=False,
        results=[
            SuiteCaseResult(
                case="case1",
                engine="python",
                passed=False,
                rounds_total=1,
                rounds_measured=1,
                median_report=cand,
                compare=comp,
                failures=[],
                report_paths=[],
            )
        ],
    )
    _meta, body = dashboard._render_suite(rep)
    assert "TTFT P95 regression" in body


# --------------------------------------------------------------------------- cli compare & ladder


def test_cli_compare_json_out_roundtrips_with_ci_gate(tmp_path: Path) -> None:
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    compare_json = tmp_path / "compare.json"
    junit_xml = tmp_path / "junit.xml"
    base_path.write_text(json.dumps(_report(ttft=10.0).to_dict()), encoding="utf-8")
    cand_path.write_text(json.dumps(_report(ttft=30.0).to_dict()), encoding="utf-8")

    code = cli.main(
        [
            "compare",
            str(base_path),
            str(cand_path),
            "--max-ttft-p95-pct",
            "10",
            "--json-out",
            str(compare_json),
        ]
    )
    assert code == 2
    assert compare_json.is_file()

    gate_code = cli.main(
        ["ci-gate", "--input", str(compare_json), "--junit-out", str(junit_xml)]
    )
    assert gate_code == 2
    assert junit_xml.is_file()


async def test_cli_ladder_and_help_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_path = _write_scenario(tmp_path / "ladder.yaml", num_requests=2)
    out_dir = tmp_path / "ladder-out"

    with pytest.raises(SystemExit) as help_exc:
        cli.build_parser().parse_args(["--help"])
    assert help_exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "ladder" in help_out
    assert "parity-ladder" in help_out
    assert "calibrate" in help_out

    with pytest.raises(SystemExit) as report_help_exc:
        cli.build_parser().parse_args(["report", "--help"])
    assert report_help_exc.value.code == 0
    assert "calibration" in capsys.readouterr().out

    mock_cfg = MockConfig(port=0, ttft_ms=1.0, itl_ms=1.0, default_output_tokens=2)
    async with MockSSEServer(mock_cfg) as live:
        exit_code = await asyncio.to_thread(
            cli.main,
            [
                "ladder",
                "--scenario",
                str(scenario_path),
                "--target",
                live.base_url,
                "--concurrencies",
                "1,2",
                "--out-dir",
                str(out_dir),
            ],
        )

    assert exit_code == 0
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    traces = ladder_runner.load_ladder_traces(manifest_path)
    assert list(traces.keys()) == [1, 2]
    assert all(len(t.requests) == 2 for t in traces.values())


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    for flag in ("--version", "-V"):
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args([flag])
        assert exc.value.code == 0
        out = capsys.readouterr().out.strip()
        assert out == f"infer-bench {__version__}"
