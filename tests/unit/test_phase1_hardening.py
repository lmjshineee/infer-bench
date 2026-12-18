"""Regression tests for Phase 1 security, redaction, NaN fail-closed, and CI gate hardening."""

from __future__ import annotations

import json
import math
import os
import stat
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from infer_bench import (
    calibration_dashboard,
    ci_gate,
    cli,
    compare,
    engines,
    ladder_runner,
    parity_dashboard,
    profiles,
    real_target,
    runner,
    scenario,
    suite,
    sweep,
)
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    CalibrationMetricScore,
    CalibrationReport,
    CompareResult,
    CompareRules,
    EngineInfo,
    LadderManifest,
    LadderStepEntry,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    RequestTraceRecord,
    ScenarioConfig,
    SuiteCaseConfig,
    SuiteConfig,
    SweepSloRules,
    TraceProvenance,
)


def _stats(p95: float = 50.0) -> LatencyStats:
    return LatencyStats(
        count=4,
        mean=p95 * 0.9,
        p50=p95 * 0.85,
        p95=p95,
        p99=p95 * 1.1,
        min=p95 * 0.5,
        max=p95 * 1.2,
    )


def _report(
    *,
    scenario_name: str = "unit",
    target_url: str = "http://127.0.0.1:8080",
    ttft_p95: float = 50.0,
    itl_p95: float = 10.0,
    e2e_p95: float = 100.0,
    tps: float = 100.0,
    error_rate: float = 0.0,
    errors: dict[str, int] | None = None,
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario_name,
        target_url=target_url,
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=error_rate,
        duration_s=1.0,
        rps=4.0,
        output_tokens_per_sec=tps,
        ttft_ms=_stats(ttft_p95),
        itl_ms=_stats(itl_p95),
        e2e_ms=_stats(e2e_p95),
        errors=dict(errors or {}),
    )


def _write_mini_scenario(path: Path, name: str = "mini") -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 1",
                "max_tokens: 2",
                "timeout_s: 5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- 1. suite traversal


@pytest.mark.parametrize(
    "bad_name",
    ["../../evil", "sub/case", "sub\\case", "..", ".", "foo\x00bar", "line\nbreak"],
)
def test_suite_rejects_unsafe_case_names(tmp_path: Path, bad_name: str) -> None:
    scen = _write_mini_scenario(tmp_path / "mini.yaml")
    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: traversal-test",
                "engines: [python]",
                "rounds: 1",
                "cases:",
                f"  - name: {json.dumps(bad_name)}",
                f"    scenario: {scen.name}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsafe path characters|must be a non-empty"):
        suite.load_suite(suite_yaml)

    bad_cfg = SuiteConfig(
        name="direct",
        engines=("python",),
        cases=(SuiteCaseConfig(name=bad_name, scenario=str(scen)),),
        target="http://127.0.0.1:8080",
    )
    with pytest.raises(ValueError, match="unsafe path characters|must be a non-empty"):
        suite.run_suite(bad_cfg, out_dir=tmp_path / "out")


# --------------------------------------------------------------------------- 2. profiles security


def test_profiles_symlink_trailing_newline_crlf_and_atomic_chmod(tmp_path: Path) -> None:
    # Trailing newline rejected by \Z-anchored regexes.
    with pytest.raises(ValueError, match="invalid profile name"):
        profiles.TargetProfile(name="prod\n", target="http://127.0.0.1:8080")
    with pytest.raises(ValueError, match="invalid environment variable name"):
        profiles.TargetProfile(
            name="prod", target="http://127.0.0.1:8080", api_key_env="API_KEY\n"
        )
    with pytest.raises(ValueError, match="CR.*LF"):
        profiles.resolve_env_api_key("MY_KEY", env={"MY_KEY": "sk-abc\r\nEvil: 1"})

    # Symlink rejected on load and save.
    real_target = tmp_path / "real.yaml"
    real_target.write_text("{}", encoding="utf-8")
    link_path = tmp_path / "link.yaml"
    link_path.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        profiles.load_profiles(link_path)
    prof = profiles.TargetProfile(
        name="prod",
        target="https://example.com",
        api_key="sk-secret",
        extra_headers={"X-API-Key": "secret-2", "X-Auth-Token": "tok", "X-Region": "us"},
    )
    with pytest.raises(ValueError, match="symlink"):
        profiles.save_profile(prof, path=link_path)

    # Sensitive headers redacted in public summary.
    pub = prof.to_public_dict()
    assert pub["extra_headers"]["X-API-Key"] == "***"
    assert pub["extra_headers"]["X-Auth-Token"] == "***"
    assert pub["extra_headers"]["X-Region"] == "us"

    # Malformed extra_headers (e.g., list) is not silently converted to {}.
    bad_yaml = tmp_path / "bad_headers.yaml"
    bad_yaml.write_text(
        "prod:\n  target: https://example.com\n  extra_headers: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extra_headers"):
        profiles.load_profiles(bad_yaml)

    # Pre-existing parent dir permissions (e.g., /tmp-like) are NOT modified by save_profile.
    existing_dir = tmp_path / "shared_parent"
    existing_dir.mkdir(mode=0o755)
    os.chmod(existing_dir, 0o755)
    saved = profiles.save_profile(prof, path=existing_dir / "profiles.yaml")
    assert stat.S_IMODE(existing_dir.stat().st_mode) == 0o755
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600


# --------------------------------------------------------------------------- 3. special-char redact


def test_special_char_secret_redacted_across_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = 'sk-"quote\\slash<tag>'
    provenance = TraceProvenance(
        source="measured",
        runtime="llama-server",
        model="qwen",
        server_args={"auth": f"Bearer {secret}"},
    )
    rep = _report(
        scenario_name=f"scen-{secret}",
        target_url=f"http://127.0.0.1:8080/{secret}",
        errors={f"err-{secret}": 1},
    )
    trace = BenchmarkTrace(
        schema_version="1.0",
        scenario=rep.scenario,
        target_url=rep.target_url,
        provenance=provenance,
        report=rep,
        requests=[
            RequestTraceRecord(
                request_id=f"req-{secret}",
                arrival_offset_ms=0.0,
                ok=True,
                prompt_tokens=16,
                output_tokens=8,
                ttft_ms=10.0,
                tpot_ms=5.0,
                e2e_ms=50.0,
            )
        ],
    )
    trace_file = tmp_path / "trace.json"
    real_target.write_trace(trace, trace_file, api_key=secret)
    trace_text = trace_file.read_text(encoding="utf-8")
    assert secret not in trace_text
    assert json.dumps(secret)[1:-1] not in trace_text

    manifest = LadderManifest(
        schema_version="1.0",
        scenario=rep.scenario,
        target_url=rep.target_url,
        concurrencies=[1],
        provenance=provenance,
        steps=[
            LadderStepEntry(
                concurrency=1,
                trace_path="steps/c1_trace.json",
                report_path="steps/c1_report.json",
                completed_requests=4,
                failed_requests=0,
                error_rate=0.0,
                output_tokens_per_sec=100.0,
                ttft_p95_ms=50.0,
                tpot_p50_ms=5.0,
                e2e_p95_ms=100.0,
            )
        ],
        notes=[f"note-{secret}"],
    )
    manifest_file = tmp_path / "manifest.json"
    ladder_runner.write_ladder_manifest(manifest, manifest_file, api_key=secret)
    manifest_text = manifest_file.read_text(encoding="utf-8")
    assert secret not in manifest_text
    assert json.dumps(secret)[1:-1] not in manifest_text

    # Parity & calibration dashboards scrub JSON-escaped server_args too.
    parity = ParityReport(
        schema_version="1.0",
        kind="single",
        title=f"parity-{secret}",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="m5",
        passed=True,
        provenance=provenance,
        deltas=[
            ParityMetricDelta(
                metric="ttft_p95_ms",
                measured=50.0,
                simulated=52.0,
                abs_diff=2.0,
                rel_error_pct=4.0,
            )
        ],
    )
    parity_html = parity_dashboard.render_parity_html(parity, api_key=secret)
    assert secret not in parity_html
    assert json.dumps(secret)[1:-1] not in parity_html

    step_parity = ParityReport(
        schema_version="1.0",
        kind="ladder",
        title=f"ladder-{secret}",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="m5",
        passed=True,
        provenance=provenance,
        steps=[],
        measured_peak_concurrency=1,
        simulated_peak_concurrency=1,
    )
    calib = CalibrationReport(
        schema_version="1.0",
        title=f"calib-{secret}",
        base_profile="m5",
        calibrated_profile_id="m5-cal",
        measured_source="measured",
        simulated_source="llm_server",
        passed=True,
        provenance=provenance,
        fit_concurrencies=[1],
        holdout_concurrencies=[],
        objective_metrics=["ttft_p95_ms"],
        evaluations=1,
        base_cost={"decodeBaseMs": 1.0},
        calibrated_cost={"decodeBaseMs": 1.0},
        param_changes=[],
        before_score=CalibrationMetricScore(4.0, None, 4.0),
        after_score=CalibrationMetricScore(4.0, None, 4.0),
        before_parity=step_parity,
        after_parity=step_parity,
        ts_profile_snippet=f"// {secret}\nexport const X = {{}};",
        rules=ParityRules(),
    )
    calib_html = calibration_dashboard.render_calibration_html(calib, api_key=secret)
    assert secret not in calib_html
    assert json.dumps(secret)[1:-1] not in calib_html

    # run_with_engine Python path redacts output JSON and returned BenchmarkReport;
    # cli._print_report_summary redacts stdout.
    async def _fake_run_benchmark(
        scen: ScenarioConfig, target_url: str, api_key: str | None = None
    ) -> BenchmarkReport:
        return _report(scenario_name=scen.name, target_url=target_url, errors={f"e-{secret}": 1})

    monkeypatch.setattr(engines, "run_benchmark", _fake_run_benchmark)
    scen_path = _write_mini_scenario(tmp_path / "scen.yaml", name="ok")
    py_info = EngineInfo(name="python", available=True, modes=("run", "mock"), source="builtin")
    out_json = tmp_path / "py_out.json"
    got_rep = engines.run_with_engine(
        py_info,
        scenario_path=scen_path,
        target_url=f"http://127.0.0.1:8080/{secret}",
        out_path=out_json,
        api_key=secret,
    )
    assert secret not in out_json.read_text(encoding="utf-8")
    assert secret not in got_rep.target_url
    assert all(secret not in k for k in got_rep.errors)

    cli._print_report_summary(rep, engine_name="python", api_key=secret)
    stdout = capsys.readouterr().out
    assert secret not in stdout

    # run_sweep & run_suite redact step/run artifacts and returned objects.
    def _fake_sweep_or_suite_run(
        engine_info: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        _ = engine_info, scenario_path
        step_rep = _report(
            scenario_name=f"scen-{secret}",
            target_url=target_url,
            errors={f"e-{secret}": 1},
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        payload = engines.redact_value(step_rep.to_dict(), api_key)
        Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return BenchmarkReport.from_dict(payload)

    monkeypatch.setattr(sweep, "run_with_engine", _fake_sweep_or_suite_run)
    monkeypatch.setattr(suite, "run_with_engine", _fake_sweep_or_suite_run)

    sweep_dir = tmp_path / "sweep_out"
    sweep_rep = sweep.run_sweep(
        scen_path,
        target_url=f"http://127.0.0.1:8080/{secret}",
        concurrencies=[1],
        out_dir=sweep_dir,
        engine="python",
        api_key=secret,
    )
    assert secret not in (sweep_dir / "steps" / "c1.json").read_text(encoding="utf-8")
    assert secret not in (sweep_dir / "summary.json").read_text(encoding="utf-8")
    assert secret not in (sweep_dir / "report.md").read_text(encoding="utf-8")
    assert secret not in sweep_rep.target_url

    suite_dir = tmp_path / "suite_out"
    suite_cfg = SuiteConfig(
        name=f"suite-{secret}",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scen_path)),),
        target=f"http://127.0.0.1:8080/{secret}",
        rounds=1,
    )
    suite_rep = suite.run_suite(suite_cfg, out_dir=suite_dir, api_key=secret)
    run_json = (suite_dir / "runs" / "c1__python__round_1.json").read_text(encoding="utf-8")
    assert secret not in run_json
    assert secret not in (suite_dir / "summary.json").read_text(encoding="utf-8")
    assert secret not in (suite_dir / "report.md").read_text(encoding="utf-8")
    assert secret not in suite_rep.name
    assert secret not in suite_rep.target_url


# --------------------------------------------------------------------------- 4. NaN fail-closed


def test_nan_and_inf_fail_closed_across_scenario_and_slo_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nan_scen = tmp_path / "nan.yaml"
    nan_scen.write_text(
        "name: bad\nmodel: m\nnum_requests: 1\nmax_concurrency: 1\ntimeout_s: .nan\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        scenario.load_scenario(nan_scen)

    inf_rate_scen = tmp_path / "inf_rate.yaml"
    inf_rate_scen.write_text(
        "name: bad\nmodel: m\nnum_requests: 1\nmax_concurrency: 1\narrival_rate_rps: .inf\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        scenario.load_scenario(inf_rate_scen)

    with pytest.raises(ValueError, match="CR.*LF"):
        runner._request_headers("sk-abc\r\nX: 1")

    base = _report()
    nan_cand = _report(
        ttft_p95=math.nan,
        itl_p95=math.nan,
        tps=math.nan,
        error_rate=math.nan,
    )
    cmp_res = compare.compare_reports(base, nan_cand, CompareRules())
    assert cmp_res.passed is False
    assert len(cmp_res.failures) == 4

    bad_rules = CompareRules(
        max_ttft_p95_pct=math.nan,
        max_itl_p95_pct=math.nan,
        max_throughput_drop_pct=math.nan,
        max_error_rate=math.nan,
    )
    cmp_nan_rules = compare.compare_reports(base, base, bad_rules)
    assert cmp_nan_rules.passed is False
    assert len(cmp_nan_rules.failures) == 4

    # CLI compare rejects nan thresholds with exit code 1.
    b_path = tmp_path / "b.json"
    c_path = tmp_path / "c.json"
    b_path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
    c_path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
    rc = cli.main(["compare", str(b_path), str(c_path), "--max-ttft-p95-pct", "nan"])
    assert rc == cli.EXIT_RUNTIME_ERROR
    _ = capsys.readouterr()

    # Sweep SLO gate fails closed on NaN error_rate and NaN p95.
    step_failures = sweep.evaluate_step_slo(
        nan_cand,
        SweepSloRules(max_ttft_p95_ms=100.0, max_itl_p95_ms=50.0, max_e2e_p95_ms=200.0),
    )
    assert len(step_failures) == 3  # error_rate, ttft_ms, itl_ms (e2e_ms is finite 100.0)


# --------------------------------------------------------------------------- 5. ci_gate interop


def test_ci_gate_compare_result_interop_multifailure_and_empty_fail_closed() -> None:
    # CompareResult.to_dict() uses "deltas" instead of "metrics".
    cmp_res = CompareResult(
        passed=False,
        failures=["TTFT regressed", "Throughput dropped"],
        deltas={"ttft_p95_pct": 50.0, "throughput_drop_pct": 25.0},
    )
    summary = ci_gate.evaluate_ci_gate(cmp_res.to_dict())
    assert summary.kind == "compare"
    assert summary.passed is False
    assert summary.failed_checks == 2
    xml = ci_gate.render_junit_xml(summary, cmp_res.to_dict())
    root = ET.fromstring(xml)
    assert len(root.findall(".//failure")) == 2
    md = ci_gate.render_github_summary(summary, cmp_res.to_dict())
    assert "ttft_p95_pct" in md

    # Multi-failure single suite case preserves ALL failure messages in JUnit XML.
    suite_payload: dict[str, Any] = {
        "name": "multi",
        "target_url": "http://127.0.0.1:8080",
        "engines": ["python"],
        "rounds": 1,
        "warmup_rounds": 0,
        "passed": False,
        "results": [
            {
                "case": "c1",
                "engine": "python",
                "passed": False,
                "rounds_total": 1,
                "rounds_measured": 1,
                "failures": ["first slo failure", "second slo failure"],
                "report_paths": [],
            }
        ],
    }
    suite_summary = ci_gate.evaluate_ci_gate(suite_payload)
    suite_xml = ci_gate.render_junit_xml(suite_summary, suite_payload)
    suite_root = ET.fromstring(suite_xml)
    failures_el = suite_root.findall(".//failure")
    assert len(failures_el) == 1
    assert "first slo failure" in (failures_el[0].text or "")
    assert "second slo failure" in (failures_el[0].text or "")

    # Failed gate with empty failures/results/steps still emits failed_checks == 1 and <failure>.
    for empty_failed in (
        {"passed": False, "failures": [], "metrics": {}},
        {
            "name": "s",
            "target_url": "http://x",
            "engines": ["python"],
            "rounds": 1,
            "warmup_rounds": 0,
            "passed": False,
            "results": [],
        },
        {
            "scenario": "sw",
            "engine": "python",
            "target_url": "http://x",
            "concurrencies": [1],
            "rules": {},
            "stopped_early": False,
            "max_safe_concurrency": None,
            "peak_safe_tok_s": 0.0,
            "steps": [],
        },
    ):
        s = ci_gate.evaluate_ci_gate(empty_failed)
        assert s.passed is False
        assert s.failed_checks == 1
        r = ET.fromstring(ci_gate.render_junit_xml(s, empty_failed))
        assert len(r.findall(".//failure")) == 1


# --------------------------------------------------------------------------- 6. CLI exception guard


def test_cli_main_catches_unexpected_exception_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-top-level-secret"

    def _boom(_args: object) -> int:
        raise RuntimeError("boom\nand newline")

    monkeypatch.setattr(cli, "_cmd_engines", _boom)
    rc = cli.main(["engines"])
    assert rc == cli.EXIT_RUNTIME_ERROR
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert "\n" not in captured.err.strip()
    assert "boom and newline" in captured.err

    # Also verify secret redaction when --api-key is passed on argv.
    def _boom_run(_args: object) -> int:
        raise AssertionError(f"unexpected {secret}")

    monkeypatch.setattr(cli, "_cmd_run", _boom_run)
    rc2 = cli.main(
        [
            "run",
            "--scenario",
            "s.yaml",
            "--target",
            "http://x",
            "--out",
            "o.json",
            "--api-key",
            secret,
        ]
    )
    assert rc2 == cli.EXIT_RUNTIME_ERROR
    err2 = capsys.readouterr().err
    assert secret not in err2
    assert "Traceback" not in err2
