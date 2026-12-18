"""Unit and CLI tests for v0.3.0 downstream closure (prefix-ab report & calibration ci-gate)."""

from __future__ import annotations

import asyncio
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infer_bench import cli
from infer_bench.ci_gate import (
    evaluate_ci_gate,
    export_ci_gate,
    render_github_summary,
    render_junit_xml,
)
from infer_bench.dashboard import (
    detect_prefix_ab_report,
    detect_report_kind,
    load_prefix_ab_report,
    render_prefix_ab_html,
    write_prefix_ab_html,
)
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import (
    BenchmarkReport,
    CalibrationMetricScore,
    CalibrationParamChange,
    CalibrationReport,
    MockConfig,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    PrefixCacheComparison,
    SimSummarySnapshot,
    TraceProvenance,
)


def _sample_prefix_ab(
    *,
    scenario: str = "prefix-ab-smoke",
    cold_p50: float | None = 80.0,
    warm_p50: float | None = 20.0,
    speedup: float | None = 4.0,
    reduction: float | None = 75.0,
) -> PrefixCacheComparison:
    return PrefixCacheComparison(
        schema_version="1.0",
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            model="qwen2.5-0.5b",
            ttft_mode="first_non_empty",
        ),
        cold_trace_path="cold_trace.json",
        warm_trace_path="warm_trace.json",
        cold_ttft_p50_ms=cold_p50,
        warm_ttft_p50_ms=warm_p50,
        cold_ttft_p95_ms=96.0 if cold_p50 is not None else None,
        warm_ttft_p95_ms=26.0 if warm_p50 is not None else None,
        ttft_p50_speedup=speedup,
        ttft_p50_reduction_pct=reduction,
        warm_cached_tokens_total=450,
        warm_prompt_tokens_total=600,
        warm_cache_hit_rate=0.75,
    )


def _sample_calibration_report(
    *,
    passed: bool = True,
    failures: list[str] | None = None,
    secret: str = "",
) -> CalibrationReport:
    delta_ok = ParityMetricDelta("output_tokens_per_sec", 200.0, 204.0, 4.0, 2.0)
    delta_fail = ParityMetricDelta("output_tokens_per_sec", 200.0, 280.0, 80.0, 40.0)
    step1 = ParityStepComparison(
        concurrency=1,
        measured_rps=20.0,
        measured_tok_s=200.0,
        measured_ttft_p50_ms=20.0,
        measured_ttft_p95_ms=25.0,
        measured_tpot_p50_ms=4.5,
        measured_e2e_p95_ms=110.0,
        simulated_cb=SimSummarySnapshot(
            strategy="continuous-batching",
            simulated=True,
            cost_model_version="measured-m5-q4-0.5b+override",
            total_requests=4,
            completed_requests=4,
            makespan_ms=200.0,
            rps=20.0,
            output_tokens_per_sec=204.0 if passed else 280.0,
            ttft_p50_ms=19.0,
            ttft_p95_ms=24.0,
            tpot_p50_ms=4.4,
            tpot_p95_ms=5.0,
            e2e_p95_ms=108.0,
        ),
        deltas=[delta_ok if passed else delta_fail],
    )
    step2 = ParityStepComparison(
        concurrency=2,
        measured_rps=16.0,
        measured_tok_s=380.0,
        measured_ttft_p50_ms=24.0,
        measured_ttft_p95_ms=30.0,
        measured_tpot_p50_ms=5.0,
        measured_e2e_p95_ms=130.0,
        simulated_cb=SimSummarySnapshot(
            strategy="continuous-batching",
            simulated=True,
            cost_model_version="measured-m5-q4-0.5b+override",
            total_requests=4,
            completed_requests=4,
            makespan_ms=250.0,
            rps=16.0,
            output_tokens_per_sec=384.0,
            ttft_p50_ms=23.0,
            ttft_p95_ms=29.0,
            tpot_p50_ms=4.9,
            tpot_p95_ms=5.5,
            e2e_p95_ms=128.0,
        ),
        deltas=[delta_ok],
    )
    after_failures = [] if passed else (failures if failures is not None else [])
    before_parity = ParityReport(
        schema_version="1.0",
        kind="ladder",
        title="before",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model="qwen2.5-0.5b"),
        passed=False,
        steps=[step1, step2],
        deltas=[delta_fail],
    )
    after_parity = ParityReport(
        schema_version="1.0",
        kind="ladder",
        title="after",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b+override",
        provenance=TraceProvenance(model="qwen2.5-0.5b"),
        passed=passed,
        steps=[step1, step2],
        deltas=[delta_ok if passed else delta_fail],
        failures=after_failures,
    )
    title = f"Calibration {secret}".strip() if secret else "Calibration Gate"
    return CalibrationReport(
        schema_version="1.0",
        title=title,
        base_profile="measured-m5-q4-0.5b",
        calibrated_profile_id="calibrated-v8",
        measured_source="measured",
        simulated_source="llm_server",
        provenance=TraceProvenance(model="qwen2.5-0.5b"),
        fit_concurrencies=[1],
        holdout_concurrencies=[2],
        objective_metrics=["output_tokens_per_sec"],
        evaluations=12,
        passed=passed,
        rules=ParityRules(max_throughput_err_pct=15.0),
        before_score=CalibrationMetricScore(
            fit_mape_pct=28.0, holdout_mape_pct=24.0, max_abs_err_pct=40.0
        ),
        after_score=CalibrationMetricScore(
            fit_mape_pct=2.0 if passed else 40.0,
            holdout_mape_pct=2.0,
            max_abs_err_pct=2.0 if passed else 40.0,
        ),
        base_cost={"decodeBaseMs": 1.0},
        calibrated_cost={"decodeBaseMs": 1.45},
        param_changes=[
            CalibrationParamChange(
                name="decodeBaseMs", before=1.0, after=1.45, rel_change_pct=45.0
            )
        ],
        before_parity=before_parity,
        after_parity=after_parity,
        ts_profile_snippet="id: 'calibrated-v8',",
        failures=[] if failures is None else failures,
    )


def test_prefix_ab_dashboard_detection_render_xss_and_redaction(tmp_path: Path) -> None:
    secret = "sk-prefix-dash-secret&<123>"
    comp = _sample_prefix_ab(scenario=f'<script>alert("xss")</script>-{secret}')

    payload = comp.to_dict()
    assert detect_prefix_ab_report(payload) is True
    assert detect_prefix_ab_report(_sample_calibration_report().to_dict()) is False
    assert (
        detect_prefix_ab_report(
            BenchmarkReport(
                scenario="s",
                target_url="http://127.0.0.1:8080",
                total_requests=1,
                completed_requests=1,
                failed_requests=0,
                error_rate=0.0,
                duration_s=1.0,
                rps=1.0,
                output_tokens_per_sec=10.0,
                ttft_ms=None,
                itl_ms=None,
                e2e_ms=None,
            ).to_dict()
        )
        is False
    )
    with pytest.raises(ValueError):
        detect_report_kind(payload)

    in_path = tmp_path / "prefix_cache_ab.json"
    out_path = tmp_path / "prefix_cache_ab.html"
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_prefix_ab_report(in_path)
    assert loaded.scenario == comp.scenario

    written = write_prefix_ab_html(in_path, out_path, api_key=secret)
    html_text = written.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "MEASURED" in html_text
    assert "4.00x" in html_text
    assert "75.00%" in html_text
    assert '<script>alert("xss")</script>' not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert secret not in html_text
    assert "sk-prefix-dash-secret" not in html_text
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html_text, re.IGNORECASE)

    # Graceful handling when TTFT metrics are None (all requests failed).
    empty_comp = _sample_prefix_ab(
        cold_p50=None,
        warm_p50=None,
        speedup=None,
        reduction=None,
    )
    empty_html = render_prefix_ab_html(empty_comp)
    assert "Cold or warm TTFT P50 unavailable" in empty_html


def test_ci_gate_calibration_pass_fail_redaction_and_fail_closed(tmp_path: Path) -> None:
    secret = "sk-cal-ci-secret-888"
    passing = _sample_calibration_report(passed=True, secret=secret)
    passing_payload = passing.to_dict()
    summary = evaluate_ci_gate(passing_payload, api_key=secret)
    assert summary.kind == "calibration"
    assert summary.passed is True
    assert summary.failed_checks == 0
    assert summary.total_checks >= 2
    assert secret not in summary.title

    junit_xml = render_junit_xml(summary, passing_payload, api_key=secret)
    assert secret not in junit_xml
    root = ET.fromstring(junit_xml)
    assert root.tag == "testsuite"
    assert root.attrib["failures"] == "0"
    testcase_names = [node.attrib["name"] for node in root.findall("testcase")]
    assert any("[fit]" in name for name in testcase_names)
    assert any("[holdout]" in name for name in testcase_names)

    md_text = render_github_summary(summary, passing_payload, api_key=secret)
    assert secret not in md_text
    assert "MEASURED" in md_text
    assert "SIMULATED" in md_text
    assert "## Score Convergence" in md_text
    assert "## Parameter Changes" in md_text
    assert "decodeBaseMs" in md_text

    # Failing calibration with empty failures must still fail closed with >= 1 failure.
    failing = _sample_calibration_report(passed=False, failures=[], secret=secret)
    failing_payload = failing.to_dict()
    failing_payload["failures"] = [f"concurrency 1: output_tokens_per_sec: token={secret}\x07"]
    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps(failing_payload), encoding="utf-8")
    junit_path = tmp_path / "junit.xml"
    md_path = tmp_path / "summary.md"
    exported = export_ci_gate(
        cal_path,
        junit_out=junit_path,
        markdown_out=md_path,
        api_key=secret,
    )
    assert exported.kind == "calibration"
    assert exported.passed is False
    assert exported.failed_checks == 1
    assert secret not in junit_path.read_text(encoding="utf-8")
    assert secret not in md_path.read_text(encoding="utf-8")
    fail_root = ET.fromstring(junit_path.read_text(encoding="utf-8"))
    assert fail_root.attrib["failures"] == "1"
    assert len(fail_root.findall(".//failure")) == 1

    # Fail-closed on empty sources or non-finite holdout score.
    bad_source = passing.to_dict()
    bad_source["measured_source"] = "   "
    with pytest.raises(ValueError, match="measured_source"):
        evaluate_ci_gate(bad_source)

    bad_score = passing.to_dict()
    bad_score["after_score"]["holdout_mape_pct"] = float("nan")
    with pytest.raises(ValueError, match="holdout_mape_pct"):
        evaluate_ci_gate(bad_score)


async def test_cli_prefix_ab_html_out_report_and_ci_gate_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-cli-v030-secret"
    scenario_path = tmp_path / "scenario.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                f"name: ab-{secret}",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 1",
                "prompt_chars: 128",
                "shared_prefix_ratio: 1.0",
                "max_tokens: 3",
                "timeout_s: 5.0",
                "seed: 42",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mock_cfg = MockConfig(
        port=0,
        ttft_ms=8.0,
        itl_ms=2.0,
        default_output_tokens=3,
        prefix_cache_ttft_factor=0.25,
    )
    ab_dir = tmp_path / "ab"
    ab_html = tmp_path / "ab.html"
    async with MockSSEServer(mock_cfg) as live:
        code = await asyncio.to_thread(
            cli.main,
            [
                "prefix-ab",
                "--scenario",
                str(scenario_path),
                "--target",
                live.base_url,
                "--out-dir",
                str(ab_dir),
                "--api-key",
                secret,
                "--html-out",
                str(ab_html),
            ],
        )
    out = capsys.readouterr().out
    assert code == 0
    assert "prefix cache ab dashboard written to:" in out
    assert secret not in out
    assert ab_html.is_file()
    assert "<svg" in ab_html.read_text(encoding="utf-8")

    # `infer-bench report` routes prefix_cache_ab.json cleanly and rejects --trace.
    routed_ab_html = tmp_path / "routed_ab.html"
    report_code = cli.main(
        [
            "report",
            "--input",
            str(ab_dir / "prefix_cache_ab.json"),
            "--out",
            str(routed_ab_html),
            "--api-key",
            secret,
        ]
    )
    assert report_code == 0
    assert routed_ab_html.is_file()
    assert secret not in routed_ab_html.read_text(encoding="utf-8")
    capsys.readouterr()

    bad_trace_code = cli.main(
        [
            "report",
            "--input",
            str(ab_dir / "prefix_cache_ab.json"),
            "--out",
            str(tmp_path / "bad.html"),
            "--trace",
            str(ab_dir / "cold_trace.json"),
        ]
    )
    bad_trace_err = capsys.readouterr().err
    assert bad_trace_code == 1
    assert "Traceback" not in bad_trace_err

    # `infer-bench ci-gate` supports calibration.json (0 pass, 2 fail).
    cal_pass_path = tmp_path / "cal_pass.json"
    cal_pass_path.write_text(
        json.dumps(_sample_calibration_report(passed=True, secret=secret).to_dict()),
        encoding="utf-8",
    )
    ci_pass_code = cli.main(
        [
            "ci-gate",
            "--input",
            str(cal_pass_path),
            "--junit-out",
            str(tmp_path / "pass-junit.xml"),
            "--markdown-out",
            str(tmp_path / "pass.md"),
            "--api-key",
            secret,
        ]
    )
    ci_pass_out = capsys.readouterr().out
    assert ci_pass_code == 0
    assert secret not in ci_pass_out
    assert "## Score Convergence" in ci_pass_out

    cal_fail_path = tmp_path / "cal_fail.json"
    cal_fail_path.write_text(
        json.dumps(
            _sample_calibration_report(
                passed=False,
                failures=[f"concurrency 1: throughput exceeded ({secret})"],
                secret=secret,
            ).to_dict()
        ),
        encoding="utf-8",
    )
    ci_fail_code = cli.main(
        [
            "ci-gate",
            "--input",
            str(cal_fail_path),
            "--api-key",
            secret,
            "--json",
        ]
    )
    ci_fail_out = capsys.readouterr().out
    assert ci_fail_code == 2
    assert secret not in ci_fail_out
    assert json.loads(ci_fail_out)["kind"] == "calibration"
