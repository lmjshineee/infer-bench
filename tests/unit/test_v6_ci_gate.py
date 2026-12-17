"""Unit tests for V6C CI gate exporters and validation contracts."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from infer_bench.ci_gate import (
    evaluate_ci_gate,
    export_ci_gate,
    render_github_summary,
    render_junit_xml,
)
from infer_bench.schemas import (
    BenchmarkReport,
    CiGateSummary,
    CompareResult,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    SimSummarySnapshot,
    SuiteCaseResult,
    SuiteReport,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
    TraceProvenance,
)

pytestmark = pytest.mark.v6_ci_gate

SECRET = "sk-v6c-unit-secret-777"


def _stats(p95: float) -> LatencyStats:
    return LatencyStats(
        count=2,
        mean=p95,
        p50=p95,
        p95=p95,
        p99=p95 * 1.1,
        min=p95 * 0.5,
        max=p95 * 1.2,
    )


def _report(
    *,
    scenario: str = "case",
    ttft_p95: float = 10.0,
    tok_s: float = 100.0,
    error_rate: float = 0.0,
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        total_requests=2,
        completed_requests=2,
        failed_requests=0,
        error_rate=error_rate,
        duration_s=1.0,
        rps=2.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p95),
        itl_ms=_stats(5.0),
        e2e_ms=_stats(40.0),
        errors={},
    )


def _suite_payload(
    *,
    name: str = "suite",
    secret: str = "",
    use_compare_failures: bool = False,
) -> dict[str, Any]:
    suffix = f"-{secret}" if secret else ""
    failure = f"compare regressed {secret}" if secret else "compare regressed"
    failing_result = SuiteCaseResult(
        case=f"case-fail{suffix}",
        engine="rust",
        rounds_total=2,
        rounds_measured=1,
        passed=False,
        median_report=_report(scenario="case", ttft_p95=90.0),
        compare=CompareResult(passed=False, failures=[failure]) if use_compare_failures else None,
        failures=[] if use_compare_failures else [failure],
    )
    report = SuiteReport(
        name=name,
        target_url="http://127.0.0.1:8080",
        engines=["python", "rust"],
        rounds=2,
        warmup_rounds=1,
        passed=False,
        results=[
            SuiteCaseResult(
                case=f"case-pass{suffix}",
                engine="python",
                rounds_total=2,
                rounds_measured=1,
                passed=True,
                median_report=_report(scenario="case", ttft_p95=20.0),
                failures=[],
            ),
            failing_result,
        ],
    )
    return report.to_dict()


def _sweep_payload(
    *,
    scenario: str = "sweep",
    secret: str = "",
    max_safe: int | None = 4,
    failed_concurrencies: tuple[int, ...] = (2,),
) -> dict[str, Any]:
    steps: list[SweepStepResult] = []
    for concurrency in (1, 2, 4):
        failed = concurrency in failed_concurrencies
        steps.append(
            SweepStepResult(
                concurrency=concurrency,
                passed=not failed,
                report=_report(
                    scenario="sweep",
                    ttft_p95=90.0 if failed else 20.0,
                ),
                failures=[f"SLO missed {secret}"] if failed else [],
                report_path=f"steps/c{concurrency}.json",
            )
        )
    report = SweepReport(
        scenario=scenario,
        engine="python",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 2, 4],
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
        stopped_early=False,
        max_safe_concurrency=max_safe,
        peak_safe_tok_s=100.0,
        steps=steps,
    )
    return report.to_dict()


def test_evaluate_compare_counts_redacts_and_strips_controls() -> None:
    payload = {
        "passed": False,
        "failures": [f"first {SECRET}\x00", f"second {SECRET}"],
        "metrics": {"ttft_ms": 1, "itl_ms": 2, "e2e_ms": 3},
    }

    summary = evaluate_ci_gate(payload, api_key=SECRET)

    assert summary == CiGateSummary(
        kind="compare",
        title="Compare gate",
        passed=False,
        total_checks=3,
        failed_checks=2,
        failures=["first ***", "second ***"],
    )
    assert evaluate_ci_gate({"passed": True, "failures": [], "metrics": {}}) == CiGateSummary(
        kind="compare",
        title="Compare gate",
        passed=True,
        total_checks=1,
        failed_checks=0,
        failures=[],
    )


def test_evaluate_suite_and_sweep_counts_and_pass_contracts() -> None:
    suite_payload = _suite_payload(
        name=f"suite-{SECRET}",
        secret=SECRET,
        use_compare_failures=True,
    )
    suite_summary = evaluate_ci_gate(suite_payload, api_key=SECRET)

    assert suite_summary.kind == "suite"
    assert suite_summary.title == "suite-***"
    assert suite_summary.passed is False
    assert suite_summary.total_checks == 2
    assert suite_summary.failed_checks == 1
    assert suite_summary.failures == ["compare regressed ***"]

    sweep_payload = _sweep_payload(scenario=f"sweep-{SECRET}", secret=SECRET, max_safe=4)
    sweep_summary = evaluate_ci_gate(sweep_payload, api_key=SECRET)

    assert sweep_summary.kind == "sweep"
    assert sweep_summary.title == "sweep-***"
    assert sweep_summary.passed is True
    assert sweep_summary.total_checks == 3
    assert sweep_summary.failed_checks == 1
    assert sweep_summary.failures == ["SLO missed ***"]

    no_safe_payload = _sweep_payload(
        scenario="no-safe",
        max_safe=None,
        failed_concurrencies=(1, 2, 4),
    )
    no_safe_summary = evaluate_ci_gate(no_safe_payload)
    assert no_safe_summary.passed is False
    assert no_safe_summary.total_checks == 3
    assert no_safe_summary.failed_checks == 3


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"unknown": 1},
        {"passed": 1, "failures": [], "metrics": {}},
        {"passed": True, "failures": "not-a-list", "metrics": {}},
        {"passed": True, "failures": [], "metrics": []},
        {"results": [], "engines": []},
        {"results": [], "steps": []},
        {
            "name": "bad-suite",
            "target_url": "http://127.0.0.1:8080",
            "engines": ["python"],
            "rounds": 1,
            "warmup_rounds": 0,
            "passed": "not-a-bool",
            "results": [],
        },
        {
            "scenario": "bad-sweep",
            "engine": "python",
            "target_url": "http://127.0.0.1:8080",
            "concurrencies": [1],
            "rules": "not-a-mapping",
            "stopped_early": False,
            "max_safe_concurrency": None,
            "peak_safe_tok_s": 0.0,
            "steps": [],
        },
    ],
)
def test_evaluate_rejects_unknown_or_invalid_payloads(payload: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_ci_gate(payload)


def test_render_junit_xml_for_all_kinds_is_parseable_redacted_and_sanitized() -> None:
    compare_payload = {
        "passed": False,
        "failures": [f"boom\x00 {SECRET} | pipe\nnext"],
        "metrics": {f"ttft\x0b{SECRET}": {"baseline": 1, "candidate": 2}},
    }
    suite_payload = _suite_payload(name=f"suite-{SECRET}", secret=SECRET)
    suite_payload["name"] = f"suite\x00-{SECRET}-<tag>"
    suite_payload["results"][0]["case"] = f"pass\x0b-{SECRET}"
    suite_payload["results"][1]["case"] = f"fail\x0c-{SECRET}"
    suite_payload["results"][1]["failures"] = [f"boom\x01 {SECRET}\nline2"]
    sweep_payload = _sweep_payload(scenario=f"sweep\x1f-{SECRET}", secret=SECRET)
    sweep_payload["steps"][1]["failures"] = [f"SLO\x0c {SECRET}"]

    for payload in (compare_payload, suite_payload, sweep_payload):
        summary = evaluate_ci_gate(payload, api_key=SECRET)
        xml_text = render_junit_xml(summary, payload, api_key=SECRET)

        assert SECRET not in xml_text
        for illegal in ("\x00", "\x01", "\x0b", "\x0c", "\x1f"):
            assert illegal not in xml_text

        root = ET.fromstring(xml_text)
        testcases = root.findall(".//testcase")
        failure_nodes = root.findall(".//failure")
        assert len(testcases) >= 1
        assert len(failure_nodes) == summary.failed_checks
        assert root.attrib["tests"] == str(len(testcases))
        assert root.attrib["failures"] == str(summary.failed_checks)
        if failure_nodes:
            assert "***" in failure_nodes[0].attrib["message"]
            assert failure_nodes[0].text == failure_nodes[0].attrib["message"]

    suite_summary = evaluate_ci_gate(suite_payload, api_key=SECRET)
    suite_root = ET.fromstring(render_junit_xml(suite_summary, suite_payload, api_key=SECRET))
    assert suite_root.attrib["name"] == "suite-***-<tag>"
    assert any("***" in testcase.attrib["name"] for testcase in suite_root.findall(".//testcase"))


def test_render_junit_xml_ensures_one_testcase_and_exact_failure_count() -> None:
    empty_suite = SuiteReport(
        name="empty",
        target_url="http://127.0.0.1:8080",
        engines=["python"],
        rounds=1,
        warmup_rounds=0,
        passed=True,
        results=[],
    ).to_dict()
    empty_summary = evaluate_ci_gate(empty_suite)
    empty_root = ET.fromstring(render_junit_xml(empty_summary, empty_suite))
    assert len(empty_root.findall(".//testcase")) == 1
    assert len(empty_root.findall(".//failure")) == 0

    mismatched_payload = {"results": [{"case": "c", "engine": "python", "passed": True}]}
    mismatched_summary = CiGateSummary(
        kind="suite",
        title="forced",
        passed=False,
        total_checks=1,
        failed_checks=1,
        failures=["forced failure"],
    )
    forced_root = ET.fromstring(
        render_junit_xml(mismatched_summary, mismatched_payload, api_key=SECRET)
    )
    forced_failures = forced_root.findall(".//failure")
    assert len(forced_root.findall(".//testcase")) == 1
    assert len(forced_failures) == 1
    assert forced_failures[0].attrib["message"] == "forced failure"


def test_render_github_summary_compare_escapes_cells_and_redacts() -> None:
    payload = {
        "passed": False,
        "failures": [f"bad {SECRET} | pipe\nnext\rthird"],
        "metrics": {
            f"metric|{SECRET}": {"baseline": 1.0, "candidate": 2.0},
            "multiline": "line1\r\nline2 | tail",
            "controls": "a\x00b\x0bc",
        },
    }
    summary = evaluate_ci_gate(payload, api_key=SECRET)

    markdown = render_github_summary(summary, payload, api_key=SECRET)

    assert "**Status:** FAIL" in markdown
    assert f"- Checks: {summary.total_checks} total, {summary.failed_checks} failed" in markdown
    assert "| Metric | Value |" in markdown
    assert SECRET not in markdown
    assert "metric\\|***" in markdown
    assert "line1<br>line2 \\| tail" in markdown
    assert "| controls | abc |" in markdown
    assert "- bad *** | pipe<br>next<br>third" in markdown
    assert "\r" not in markdown
    assert "\x00" not in markdown
    assert "\x0b" not in markdown

    passing = {"passed": True, "failures": [], "metrics": {"ok": 1}}
    passing_markdown = render_github_summary(evaluate_ci_gate(passing), passing)
    assert "**Status:** PASS" in passing_markdown


def test_render_github_summary_suite_and_sweep_tables_escape_and_redact() -> None:
    suite_payload = _suite_payload(name=f"suite|{SECRET}", secret=SECRET)
    suite_payload["name"] = f"suite|{SECRET}\r\nnext"
    suite_payload["results"][0]["case"] = f"case|{SECRET}\r\nnext"
    suite_payload["results"][1]["failures"] = [f"fail {SECRET} | pipe\r\nnext"]
    suite_summary = evaluate_ci_gate(suite_payload, api_key=SECRET)
    suite_markdown = render_github_summary(suite_summary, suite_payload, api_key=SECRET)

    assert "**Status:** FAIL" in suite_markdown
    assert "| Case | Engine | Status | Rounds |" in suite_markdown
    assert "case\\|***<br>next" in suite_markdown
    assert "- fail *** | pipe<br>next" in suite_markdown
    assert SECRET not in suite_markdown

    sweep_payload = _sweep_payload(scenario=f"sweep|{SECRET}", secret=SECRET, max_safe=4)
    sweep_payload["steps"][1]["failures"] = [f"SLO {SECRET} | pipe\r\nnext"]
    sweep_summary = evaluate_ci_gate(sweep_payload, api_key=SECRET)
    sweep_markdown = render_github_summary(sweep_summary, sweep_payload, api_key=SECRET)

    assert sweep_summary.passed is True
    assert "**Status:** PASS" in sweep_markdown
    assert "- Checks: 3 total, 1 failed" in sweep_markdown
    assert "- Max safe concurrency: 4" in sweep_markdown
    assert "| Concurrency | Status |" in sweep_markdown
    assert "SLO *** \\| pipe<br>next" in sweep_markdown
    assert SECRET not in sweep_markdown


def test_export_ci_gate_creates_parents_populates_paths_and_keeps_input(
    tmp_path: Path,
) -> None:
    payload = _sweep_payload(scenario=f"sweep-{SECRET}", secret=SECRET)
    source_text = json.dumps(payload, indent=2)
    input_path = tmp_path / "summary.json"
    input_path.write_text(source_text, encoding="utf-8")
    junit_path = tmp_path / "nested" / "junit" / "result.xml"
    markdown_path = tmp_path / "nested" / "md" / "result.md"

    summary = export_ci_gate(
        input_path,
        junit_out=junit_path,
        markdown_out=markdown_path,
        api_key=SECRET,
    )

    assert summary.kind == "sweep"
    assert summary.junit_xml_path == str(junit_path)
    assert summary.markdown_path == str(markdown_path)
    assert junit_path.is_file()
    assert markdown_path.is_file()
    assert input_path.read_text(encoding="utf-8") == source_text
    assert SECRET not in junit_path.read_text(encoding="utf-8")
    assert SECRET not in markdown_path.read_text(encoding="utf-8")
    assert SECRET not in json.dumps(summary.to_dict())
    root = ET.fromstring(junit_path.read_text(encoding="utf-8"))
    assert root.attrib["failures"] == str(summary.failed_checks)

    compare_path = tmp_path / "compare.json"
    compare_path.write_text(
        json.dumps({"passed": True, "failures": [], "metrics": {"ok": 1}}),
        encoding="utf-8",
    )
    returned = export_ci_gate(compare_path)
    assert returned.kind == "compare"
    assert returned.junit_xml_path is None
    assert returned.markdown_path is None


def test_export_ci_gate_rejects_invalid_json_and_unknown_payload(tmp_path: Path) -> None:
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError):
        export_ci_gate(invalid_json)

    non_object = tmp_path / "list.json"
    non_object.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        export_ci_gate(non_object)

    unknown = tmp_path / "unknown.json"
    unknown.write_text('{"unknown": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        export_ci_gate(unknown)


def _sim_snapshot(
    *,
    strategy: str = "continuous-batching",
    tok_s: float = 110.0,
) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy=strategy,
        simulated=True,
        cost_model_version="measured-m5-q4-0.5b",
        total_requests=2,
        completed_requests=2,
        makespan_ms=100.0,
        rps=20.0,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=10.0,
        ttft_p95_ms=15.0,
        tpot_p50_ms=4.0,
        tpot_p95_ms=5.0,
        e2e_p95_ms=50.0,
    )


def _parity_single_payload(*, passed: bool, secret: str = "") -> dict[str, Any]:
    suffix = f"-{secret}" if secret else ""
    deltas = [
        ParityMetricDelta("makespan_ms", 100.0, 105.0, 5.0, 5.0),
        ParityMetricDelta("ttft_p95_ms", 10.0, 15.0, 5.0, 50.0),
    ]
    failures = (
        []
        if passed
        else [f"ttft_p95_ms: relative error 50.000% exceeds limit ±15% {secret}".strip()]
    )
    return ParityReport(
        schema_version="1.0",
        kind="single",
        title=f"single-parity|pipe{suffix}",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model=f"qwen{suffix}"),
        passed=passed,
        rules=ParityRules(max_ttft_p95_err_pct=15.0),
        measured_report=_report(scenario=f"real{suffix}"),
        simulated_cb=_sim_snapshot(),
        simulated_fcfs=_sim_snapshot(strategy="fcfs", tok_s=90.0),
        deltas=deltas,
        failures=failures,
    ).to_dict()


def _parity_ladder_payload(*, passed: bool, secret: str = "") -> dict[str, Any]:
    suffix = f"-{secret}" if secret else ""
    steps = [
        ParityStepComparison(
            concurrency=1,
            measured_rps=4.0,
            measured_tok_s=200.0,
            measured_ttft_p50_ms=18.0,
            measured_ttft_p95_ms=25.0,
            measured_tpot_p50_ms=4.5,
            measured_e2e_p95_ms=300.0,
            simulated_cb=_sim_snapshot(tok_s=205.0),
            deltas=[
                ParityMetricDelta("output_tokens_per_sec", 200.0, 205.0, 5.0, 2.5),
                ParityMetricDelta("ttft_p95_ms", 25.0, 24.0, -1.0, -4.0),
            ],
        ),
        ParityStepComparison(
            concurrency=4,
            measured_rps=8.0,
            measured_tok_s=450.0,
            measured_ttft_p50_ms=80.0,
            measured_ttft_p95_ms=95.0,
            measured_tpot_p50_ms=7.0,
            measured_e2e_p95_ms=520.0,
            simulated_cb=_sim_snapshot(tok_s=650.0),
            deltas=[
                ParityMetricDelta("output_tokens_per_sec", 450.0, 650.0, 200.0, 44.444),
                ParityMetricDelta("ttft_p95_ms", 95.0, 60.0, -35.0, -36.842),
            ],
        ),
    ]
    failures = (
        []
        if passed
        else [
            (
                "concurrency 4: output_tokens_per_sec: "
                f"relative error 44.444% exceeds limit ±20% {secret}"
            ).strip(),
            "concurrency 4: ttft_p95_ms: relative error -36.842% exceeds limit ±20%",
        ]
    )
    return ParityReport(
        schema_version="1.0",
        kind="ladder",
        title=f"ladder-parity|pipe{suffix}",
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=TraceProvenance(model=f"qwen{suffix}"),
        passed=passed,
        rules=ParityRules(max_throughput_err_pct=20.0, max_ttft_p95_err_pct=20.0),
        steps=steps,
        measured_peak_concurrency=4,
        simulated_peak_concurrency=4,
        failures=failures,
    ).to_dict()


def test_evaluate_ci_gate_parity_single_and_ladder_pass_and_fail(tmp_path: Path) -> None:
    single_pass = _parity_single_payload(passed=True)
    summary_single_pass = evaluate_ci_gate(single_pass)
    assert summary_single_pass.kind == "parity"
    assert summary_single_pass.passed is True
    assert summary_single_pass.total_checks == 2
    assert summary_single_pass.failed_checks == 0
    assert summary_single_pass.failures == []

    single_fail = _parity_single_payload(passed=False, secret=SECRET)
    summary_single_fail = evaluate_ci_gate(single_fail, api_key=SECRET)
    assert summary_single_fail.kind == "parity"
    assert summary_single_fail.passed is False
    assert summary_single_fail.total_checks == 2
    assert summary_single_fail.failed_checks == 1
    assert SECRET not in summary_single_fail.title
    assert SECRET not in json.dumps(summary_single_fail.failures)

    ladder_fail = _parity_ladder_payload(passed=False, secret=SECRET)
    ladder_fail["title"] = f"ladder\x00-{SECRET}"
    ladder_summary = evaluate_ci_gate(ladder_fail, api_key=SECRET)
    assert ladder_summary.kind == "parity"
    assert ladder_summary.passed is False
    assert ladder_summary.total_checks == 4
    assert ladder_summary.failed_checks == 2
    assert SECRET not in ladder_summary.title
    assert "\x00" not in ladder_summary.title

    xml_text = render_junit_xml(ladder_summary, ladder_fail, api_key=SECRET)
    assert SECRET not in xml_text
    root = ET.fromstring(xml_text)
    assert root.attrib["tests"] == "4"
    assert root.attrib["failures"] == "2"
    testcases = root.findall("testcase")
    assert [case.attrib["name"] for case in testcases] == [
        "concurrency 1 / output_tokens_per_sec",
        "concurrency 1 / ttft_p95_ms",
        "concurrency 4 / output_tokens_per_sec",
        "concurrency 4 / ttft_p95_ms",
    ]
    assert testcases[2].find("failure") is not None
    assert testcases[3].find("failure") is not None

    md_text = render_github_summary(ladder_summary, ladder_fail, api_key=SECRET)
    assert "**Status:** FAIL" in md_text
    assert "- Mode: ladder" in md_text
    assert "- Labels: MEASURED (measured) vs SIMULATED (llm_server)" in md_text
    assert "- Cost model: measured-m5-q4-0.5b" in md_text
    assert "- Peak concurrency (measured / simulated): 4 / 4" in md_text
    assert "## Concurrency Ladder" in md_text
    assert SECRET not in md_text

    single_md = render_github_summary(summary_single_fail, single_fail, api_key=SECRET)
    assert "- Mode: single" in single_md
    assert "## Deltas" in single_md
    assert SECRET not in single_md

    in_path = tmp_path / "parity.json"
    junit_path = tmp_path / "parity.xml"
    md_path = tmp_path / "parity.md"
    in_path.write_text(json.dumps(ladder_fail), encoding="utf-8")
    exported = export_ci_gate(
        in_path,
        junit_out=junit_path,
        markdown_out=md_path,
        api_key=SECRET,
    )
    assert exported.kind == "parity"
    assert exported.junit_xml_path == str(junit_path)
    assert exported.markdown_path == str(md_path)
    assert SECRET not in junit_path.read_text(encoding="utf-8")
    assert SECRET not in md_path.read_text(encoding="utf-8")


def test_evaluate_ci_gate_rejects_malformed_or_ambiguous_parity_payloads() -> None:
    blank_cost = _parity_single_payload(passed=True)
    blank_cost["cost_model_version"] = "   "
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_ci_gate(blank_cost)

    fake_sim = _parity_single_payload(passed=True)
    fake_sim["simulated_cb"]["simulated"] = False
    with pytest.raises(ValueError, match="invalid parity payload"):
        evaluate_ci_gate(fake_sim)

    parity_and_suite = _parity_single_payload(passed=True)
    parity_and_suite["results"] = []
    with pytest.raises(ValueError, match="both parity and suite"):
        evaluate_ci_gate(parity_and_suite)

    parity_and_sweep = _parity_ladder_payload(passed=True)
    parity_and_sweep["concurrencies"] = [1, 4]
    with pytest.raises(ValueError, match="both parity and sweep"):
        evaluate_ci_gate(parity_and_sweep)
