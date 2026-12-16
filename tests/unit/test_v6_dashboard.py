"""Unit tests for V6A: offline HTML/SVG dashboard renderer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from infer_bench.dashboard import (
    detect_report_kind,
    load_report_artifact,
    render_dashboard_html,
    write_dashboard_html,
)
from infer_bench.schemas import (
    BenchmarkReport,
    LatencyStats,
    SuiteCaseResult,
    SuiteReport,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
)

pytestmark = pytest.mark.v6_dashboard

SECRET = "sk-v6a-unit-secret-777"

EXTERNAL_ASSET_RE = re.compile(
    r"""(?:<script[^>]+src=|<link[^>]+href=|@import\s+url\()\s*['"]?https?://""",
    re.IGNORECASE,
)


def _stats(p95: float) -> LatencyStats:
    return LatencyStats(
        count=10,
        mean=p95 * 0.85,
        p50=p95 * 0.8,
        p95=p95,
        p99=p95 * 1.15,
        min=p95 * 0.5,
        max=p95 * 1.25,
    )


def _run_report(
    *,
    scenario: str = "chat-short",
    ttft_p95: float = 42.0,
    tok_s: float = 1200.0,
    error_rate: float = 0.0,
    ttft_none: bool = False,
    errors: dict[str, int] | None = None,
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        total_requests=20,
        completed_requests=int(round(20 * (1.0 - error_rate))),
        failed_requests=int(round(20 * error_rate)),
        error_rate=error_rate,
        duration_s=1.5,
        rps=13.33,
        output_tokens_per_sec=tok_s,
        ttft_ms=None if ttft_none else _stats(ttft_p95),
        itl_ms=_stats(6.5),
        e2e_ms=_stats(140.0),
        errors=dict(errors or {}),
    )


def _suite_report(*, secret: str = "") -> SuiteReport:
    fail_msg = f"ttft_p95 regressed ({secret})" if secret else "ttft_p95 regressed"
    return SuiteReport(
        name='suite-<script>alert("x")</script>',
        target_url="http://127.0.0.1:8080",
        engines=["python", "rust"],
        rounds=3,
        warmup_rounds=1,
        passed=False,
        results=[
            SuiteCaseResult(
                case="short",
                engine="python",
                passed=True,
                rounds_total=3,
                rounds_measured=2,
                median_report=_run_report(scenario="short", ttft_p95=30.0, tok_s=900.0),
                failures=[],
            ),
            SuiteCaseResult(
                case="short",
                engine="rust",
                passed=False,
                rounds_total=3,
                rounds_measured=2,
                median_report=_run_report(
                    scenario="short", ttft_p95=95.0, tok_s=1500.0, error_rate=0.1
                ),
                failures=[fail_msg],
            ),
            SuiteCaseResult(
                case="long & <b>heavy</b>",
                engine="python",
                passed=False,
                rounds_total=3,
                rounds_measured=2,
                median_report=None,
                failures=["median_report missing for <img src=x onerror=alert(1)>"],
            ),
        ],
    )


def _sweep_report(*, secret: str = "", max_safe: int | None = 4) -> SweepReport:
    fail_msg = f"TTFT P95 exceeded limit ({secret})" if secret else "TTFT P95 exceeded limit"
    return SweepReport(
        scenario="knee-<b>test</b>",
        engine="rust",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 4, 8],
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
        stopped_early=True,
        max_safe_concurrency=max_safe,
        peak_safe_tok_s=2400.0,
        steps=[
            SweepStepResult(
                concurrency=1,
                passed=True,
                report=_run_report(scenario="knee", ttft_p95=20.0, tok_s=800.0),
            ),
            SweepStepResult(
                concurrency=4,
                passed=True,
                report=_run_report(scenario="knee", ttft_p95=45.0, tok_s=2400.0),
            ),
            SweepStepResult(
                concurrency=8,
                passed=False,
                report=_run_report(scenario="knee", ttft_p95=120.0, tok_s=2100.0),
                failures=[fail_msg],
            ),
        ],
    )


# --------------------------------------------------------------------------- detection


def test_detect_report_kind_all_three_and_rejects_unknown() -> None:
    assert detect_report_kind(_run_report().to_dict()) == "run"
    assert detect_report_kind(_suite_report().to_dict()) == "suite"
    assert detect_report_kind(_sweep_report().to_dict()) == "sweep"

    with pytest.raises(ValueError):
        detect_report_kind({"hello": "world"})
    with pytest.raises(ValueError):
        detect_report_kind({"total_requests": 10})  # missing output_tokens_per_sec
    with pytest.raises(ValueError):
        detect_report_kind({"steps": [], "concurrencies": []})  # missing rules
    with pytest.raises(ValueError):
        detect_report_kind(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        detect_report_kind(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- loading/writing


def test_load_report_artifact_roundtrip_and_error_paths(tmp_path: Path) -> None:
    reports = {
        "run": _run_report(),
        "suite": _suite_report(),
        "sweep": _sweep_report(),
    }
    for expected_kind, report in reports.items():
        path = tmp_path / f"{expected_kind}.json"
        path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
        kind, loaded = load_report_artifact(path)
        assert kind == expected_kind
        assert type(loaded) is type(report)
        assert loaded.to_dict() == report.to_dict()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_report_artifact(bad_json)

    unknown_json = tmp_path / "unknown.json"
    unknown_json.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_report_artifact(unknown_json)

    with pytest.raises(FileNotFoundError):
        load_report_artifact(tmp_path / "missing.json")


def test_write_dashboard_html_creates_dirs_and_writes_utf8(tmp_path: Path) -> None:
    report = _run_report(scenario="中文场景 <tag>")
    in_path = tmp_path / "run.json"
    out_path = tmp_path / "deep" / "nested" / "run.html"
    in_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False), encoding="utf-8")

    written = write_dashboard_html(
        in_path,
        out_path,
        title="战报 <script>evil()</script>",
        api_key=SECRET,
    )
    assert written == out_path
    assert out_path.is_file()
    html_text = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "中文场景" in html_text
    assert "&lt;tag&gt;" in html_text
    assert "<script>evil()" not in html_text


# --------------------------------------------------------------------------- run report


def test_render_run_report_charts_cards_errors_and_none_buckets() -> None:
    report = _run_report(
        scenario='<img src=x onerror="alert(1)">',
        error_rate=0.1,
        errors={"http_429": 2, "bad<key>": 1},
        ttft_none=True,
    )
    html_text = render_dashboard_html(report)

    assert html_text.startswith("<!DOCTYPE html>")
    assert "<style>" in html_text
    assert "<svg" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script" not in html_text.lower()
    assert '<img src=x onerror="alert(1)">' not in html_text
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html_text
    assert "bad&lt;key&gt;" in html_text
    assert "http_429" in html_text
    assert "1200.00" in html_text
    # None TTFT bucket and missing error table entries render as "-".
    assert "TTFT (ms)" in html_text
    assert ">-<" in html_text
    # Default title includes escaped scenario.
    assert "infer-bench run" in html_text


def test_render_run_report_empty_errors_shows_placeholder() -> None:
    html_text = render_dashboard_html(_run_report())
    assert "No errors recorded." in html_text
    assert "http_429" not in html_text


# --------------------------------------------------------------------------- suite report


def test_render_suite_report_bar_charts_matrix_and_failures() -> None:
    report = _suite_report(secret="")
    html_text = render_dashboard_html(report)

    assert html_text.startswith("<!DOCTYPE html>")
    assert "<svg" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_text
    assert "PASS" in html_text and "FAIL" in html_text
    assert "ttft_p95 regressed" in html_text
    assert "median_report missing for &lt;img src=x onerror=alert(1)&gt;" in html_text
    assert "long &amp; &lt;b&gt;heavy&lt;/b&gt;" in html_text
    assert "no report" in html_text
    # Bar chart series include both engines.
    assert ">python<" in html_text
    assert ">rust<" in html_text
    # Overall status badge.
    assert "badge fail" in html_text


def test_render_suite_report_redacts_secret_and_handles_empty_results() -> None:
    report = _suite_report(secret=SECRET)
    html_text = render_dashboard_html(report, api_key=SECRET)
    assert SECRET not in html_text
    assert "***" in html_text

    empty = SuiteReport(
        name="empty suite",
        target_url="http://127.0.0.1:8080",
        engines=["python"],
        rounds=1,
        warmup_rounds=0,
        passed=True,
        results=[],
    )
    empty_html = render_dashboard_html(empty)
    assert "No suite results recorded." in empty_html
    assert "No failures recorded." in empty_html


# --------------------------------------------------------------------------- sweep report


def test_render_sweep_report_knee_curves_table_and_failures() -> None:
    report = _sweep_report()
    html_text = render_dashboard_html(report)

    assert html_text.startswith("<!DOCTYPE html>")
    assert "<svg" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script" not in html_text.lower()
    assert "2400" in html_text
    assert "PASS" in html_text and "FAIL" in html_text
    assert "knee-&lt;b&gt;test&lt;/b&gt;" in html_text
    assert "TTFT P95 exceeded limit" in html_text
    assert "SLO 50.0 ms" in html_text
    assert "Max safe concurrency" in html_text
    assert "SLO max error rate" in html_text


def test_render_sweep_report_no_safe_concurrency_marks_none() -> None:
    report = _sweep_report(max_safe=None)
    report.peak_safe_tok_s = 0.0
    html_text = render_dashboard_html(report)
    assert ">NONE<" in html_text
    assert "No concurrency step satisfied all SLO constraints." in html_text
    assert "Sweep stopped early after the first SLO violation." in html_text


def test_render_sweep_report_handles_missing_step_report() -> None:
    report = _sweep_report()
    report.steps.append(
        SweepStepResult(
            concurrency=16,
            passed=False,
            report=None,
            failures=["engine execution failed: <boom>"],
        )
    )
    html_text = render_dashboard_html(report)
    assert "engine execution failed: &lt;boom&gt;" in html_text
    assert ">c16<" in html_text


def test_render_dashboard_html_rejects_unsupported_report_type() -> None:
    with pytest.raises(TypeError):
        render_dashboard_html({"not": "a report"})  # type: ignore[arg-type]


# --------------------------------------------------------------------------- security


def test_xss_escaping_and_secret_redaction_across_all_reports() -> None:
    secret = "sk-v6a-dashboard-secret-999"
    for report in (
        _run_report(scenario='<img src=x onerror="alert(1)">'),
        _suite_report(secret=secret),
        _sweep_report(secret=secret),
    ):
        html_text = render_dashboard_html(
            report,
            title='Report <script>evil()</script>',
            api_key=secret,
        )
        assert EXTERNAL_ASSET_RE.search(html_text) is None
        assert "<script>alert" not in html_text
        assert "<script>evil()" not in html_text
        assert '<img src=x onerror="alert(1)">' not in html_text
        assert secret not in html_text
        assert "Report &lt;script&gt;evil()&lt;/script&gt;" in html_text


def test_redaction_handles_html_special_characters_in_api_key() -> None:
    key = "sk-a&b<c>"
    report = _run_report(scenario=f"leaked {key} here")
    html_text = render_dashboard_html(report, api_key=key)
    assert key not in html_text
    assert "sk-a&amp;b&lt;c&gt;" not in html_text
    assert "leaked *** here" in html_text


def test_empty_api_key_is_not_redacted() -> None:
    report = _run_report(scenario="plain scenario")
    html_text = render_dashboard_html(report, api_key="")
    assert "plain scenario" in html_text
