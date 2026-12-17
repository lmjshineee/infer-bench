"""Unit tests for V8C: offline Before/After calibration HTML/SVG dashboard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from infer_bench.calibration_dashboard import (
    detect_calibration_report,
    load_calibration_report,
    render_calibration_html,
    write_calibration_html,
)
from infer_bench.schemas import (
    BenchmarkReport,
    CalibrationMetricScore,
    CalibrationParamChange,
    CalibrationReport,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    SimSummarySnapshot,
    SuiteReport,
    SweepReport,
    SweepSloRules,
    TraceProvenance,
)

pytestmark = pytest.mark.v8_dashboard

SECRET = "sk-v8c-unit-secret-987"

EXTERNAL_ASSET_RE = re.compile(
    r"""(?:<script[^>]+src=|<link[^>]+href=|@import\s+url\()\s*['"]?https?://""",
    re.IGNORECASE,
)


def _provenance(*, model: str = "qwen2.5-0.5b-instruct-q4_k_m") -> TraceProvenance:
    return TraceProvenance(
        source="measured",
        runtime="llama-server",
        runtime_version="1.1.1",
        model=model,
        model_sha256="abcdef" * 10 + "abcd",
        server_args={"parallel": 8, "ctx_size": 16384},
        temperature=0.0,
        cache_prompt=True,
        ttft_mode="first_non_empty",
    )


def _snapshot(
    *,
    tok_s: float,
    ttft_p95: float,
    cost_model_version: str = "measured-m5-q4-0.5b",
) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy="continuous-batching",
        simulated=True,
        cost_model_version=cost_model_version,
        total_requests=4,
        completed_requests=4,
        makespan_ms=4000.0,
        rps=1.0,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=ttft_p95 * 0.8,
        ttft_p95_ms=ttft_p95,
        tpot_p50_ms=8.0,
        tpot_p95_ms=9.0,
        e2e_p95_ms=1200.0,
        avg_decode_batch_size=2.0,
        prefix_token_hit_rate=0.0,
        kv_peak_physical_blocks=64,
    )


def _step(
    concurrency: int,
    *,
    measured_tok_s: float,
    measured_ttft_p95: float,
    sim_tok_s: float,
    sim_ttft_p95: float,
    rel_error_pct: float,
    cost_model_version: str = "measured-m5-q4-0.5b",
) -> ParityStepComparison:
    deltas = [
        ParityMetricDelta(
            metric="output_tokens_per_sec",
            measured=measured_tok_s,
            simulated=sim_tok_s,
            abs_diff=sim_tok_s - measured_tok_s,
            rel_error_pct=rel_error_pct,
        ),
        ParityMetricDelta(
            metric="ttft_p95_ms",
            measured=measured_ttft_p95,
            simulated=sim_ttft_p95,
            abs_diff=sim_ttft_p95 - measured_ttft_p95,
            rel_error_pct=rel_error_pct,
        ),
    ]
    return ParityStepComparison(
        concurrency=concurrency,
        measured_rps=1.0,
        measured_tok_s=measured_tok_s,
        measured_ttft_p50_ms=measured_ttft_p95 * 0.8,
        measured_ttft_p95_ms=measured_ttft_p95,
        measured_tpot_p50_ms=8.0,
        measured_e2e_p95_ms=1200.0,
        simulated_cb=_snapshot(
            tok_s=sim_tok_s,
            ttft_p95=sim_ttft_p95,
            cost_model_version=cost_model_version,
        ),
        deltas=deltas,
    )


def _parity(*, after: bool, title: str, xss: str = "", secret: str = "") -> ParityReport:
    steps = []
    for concurrency in (1, 2, 4):
        measured_tok = 200.0 * concurrency
        measured_ttft = 60.0 * concurrency
        if after:
            sim_tok = measured_tok * 1.02
            sim_ttft = measured_ttft * 1.03
            rel = 2.5
            cost_version = "measured-m5-q4-0.5b+override"
        else:
            sim_tok = measured_tok * 0.4
            sim_ttft = measured_ttft * 2.2
            rel = -60.0
            cost_version = "measured-m5-q4-0.5b"
        steps.append(
            _step(
                concurrency,
                measured_tok_s=measured_tok,
                measured_ttft_p95=measured_ttft,
                sim_tok_s=sim_tok,
                sim_ttft_p95=sim_ttft,
                rel_error_pct=rel,
                cost_model_version=cost_version,
            )
        )
    return ParityReport(
        schema_version="1.0",
        kind="ladder",
        title=title,
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version=(
            "measured-m5-q4-0.5b+override" if after else "measured-m5-q4-0.5b"
        ),
        provenance=_provenance(model=f"model {xss} {secret}".strip()),
        passed=after,
        rules=ParityRules(max_throughput_err_pct=15.0),
        steps=steps,
        failures=[],
        notes=[],
    )


def _report(
    *,
    passed: bool = True,
    xss: str = "",
    secret: str = "",
    include_steps: bool = True,
) -> CalibrationReport:
    before_parity = _parity(
        after=False,
        title=f"Before {xss} {secret}".strip(),
        xss=xss,
        secret=secret,
    )
    after_parity = _parity(
        after=True,
        title=f"After {xss} {secret}".strip(),
        xss=xss,
        secret=secret,
    )
    if not include_steps:
        before_parity.steps = []
        after_parity.steps = []
    snippet = f"// profile {xss} {secret}\nid: 'measured-m5-q4-0.5b-v2',".strip()
    provenance = (
        _provenance(model=f"qwen2.5-0.5b {xss} {secret}".strip())
        if (xss or secret)
        else _provenance()
    )
    return CalibrationReport(
        schema_version="1.0",
        title=f"V8 calibration {xss} {secret}".strip(),
        base_profile="measured-m5-q4-0.5b",
        calibrated_profile_id="measured-m5-q4-0.5b-v2",
        measured_source="measured",
        simulated_source="llm_server",
        provenance=provenance,
        fit_concurrencies=[1, 4],
        holdout_concurrencies=[2],
        objective_metrics=["output_tokens_per_sec", "ttft_p95_ms"],
        evaluations=24,
        passed=passed,
        rules=ParityRules(max_throughput_err_pct=15.0),
        before_score=CalibrationMetricScore(
            fit_mape_pct=62.5, holdout_mape_pct=58.0, max_abs_err_pct=140.0
        ),
        after_score=CalibrationMetricScore(
            fit_mape_pct=2.1, holdout_mape_pct=3.4, max_abs_err_pct=6.5
        ),
        base_cost={"decodeFlopsPerSecond": 1_000_000_000_000.0, "stepOverheadMs": 1.83},
        calibrated_cost={"decodeFlopsPerSecond": 400_000_000_000.0, "stepOverheadMs": 1.83},
        param_changes=[
            CalibrationParamChange(
                name="decodeFlopsPerSecond",
                before=1_000_000_000_000.0,
                after=400_000_000_000.0,
                rel_change_pct=-60.0,
            ),
            CalibrationParamChange(
                name="decodeMsPerRequest",
                before=0.086,
                after=0.9,
                rel_change_pct=946.51,
            ),
        ],
        before_parity=before_parity,
        after_parity=after_parity,
        ts_profile_snippet=snippet,
        failures=[f"sample failure {xss} {secret}".strip()],
        notes=[f"sample note {xss} {secret}".strip()],
    )


def _other_report_payloads() -> list[dict[str, object]]:
    stats = LatencyStats(count=4, mean=1.0, p50=1.0, p95=1.0, p99=1.0, min=0.5, max=1.5)
    benchmark = BenchmarkReport(
        scenario="burst",
        target_url="http://127.0.0.1:8099",
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=0.0,
        duration_s=1.0,
        rps=4.0,
        output_tokens_per_sec=100.0,
        ttft_ms=stats,
        itl_ms=stats,
        e2e_ms=stats,
    )
    suite = SuiteReport(
        name="matrix",
        target_url="http://127.0.0.1:8099",
        engines=["python"],
        rounds=1,
        warmup_rounds=0,
        passed=True,
    )
    sweep = SweepReport(
        scenario="sweep",
        engine="python",
        target_url="http://127.0.0.1:8099",
        concurrencies=[1, 2],
        rules=SweepSloRules(),
        stopped_early=False,
        max_safe_concurrency=2,
        peak_safe_tok_s=100.0,
    )
    return [
        _parity(after=False, title="before").to_dict(),
        benchmark.to_dict(),
        suite.to_dict(),
        sweep.to_dict(),
    ]


# --------------------------------------------------------------------------- detection


def test_detect_calibration_report_accepts_report_and_rejects_other_kinds() -> None:
    payload = _report().to_dict()
    assert detect_calibration_report(payload) is True
    for other in _other_report_payloads():
        assert detect_calibration_report(other) is False
    assert detect_calibration_report({}) is False
    assert detect_calibration_report({"unrelated": 1}) is False
    assert detect_calibration_report(None) is False  # type: ignore[arg-type]
    assert detect_calibration_report(["not", "dict"]) is False  # type: ignore[arg-type]


def test_detect_calibration_report_rejects_malformed_required_fields() -> None:
    base = _report().to_dict()
    for key in (
        "base_profile",
        "calibrated_profile_id",
        "measured_source",
        "simulated_source",
        "ts_profile_snippet",
    ):
        broken = dict(base)
        broken[key] = "   "
        assert detect_calibration_report(broken) is False
        broken[key] = 123
        assert detect_calibration_report(broken) is False
    for key in (
        "before_parity",
        "after_parity",
        "before_score",
        "after_score",
        "provenance",
        "base_cost",
        "calibrated_cost",
    ):
        broken = dict(base)
        broken[key] = "not-a-mapping"
        assert detect_calibration_report(broken) is False
    for key in ("fit_concurrencies", "holdout_concurrencies"):
        broken = dict(base)
        broken[key] = {"not": "a-list"}
        assert detect_calibration_report(broken) is False


# --------------------------------------------------------------------------- loading/writing


def test_load_calibration_report_roundtrip_and_error_paths(tmp_path: Path) -> None:
    report = _report()
    good = tmp_path / "calibration.json"
    good.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    loaded = load_calibration_report(good)
    assert type(loaded) is CalibrationReport
    assert loaded.to_dict() == report.to_dict()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration_report(bad_json)

    invalid_payload = tmp_path / "invalid.json"
    invalid_payload.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration_report(invalid_payload)

    not_object = tmp_path / "list.json"
    not_object.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration_report(not_object)

    with pytest.raises(FileNotFoundError):
        load_calibration_report(tmp_path / "missing.json")


def test_write_calibration_html_creates_dirs_writes_utf8_and_redacts(tmp_path: Path) -> None:
    secret = "sk-v8c-write-secret"
    report = _report(secret=secret)
    in_path = tmp_path / "calibration.json"
    in_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False), encoding="utf-8")
    out_path = tmp_path / "deep" / "nested" / "calibration.html"

    written = write_calibration_html(
        in_path,
        out_path,
        title="校准战报 <script>evil()</script>",
        api_key=secret,
    )
    assert written == out_path
    assert out_path.is_file()
    html_text = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "校准战报" in html_text
    assert "&lt;script&gt;evil()&lt;/script&gt;" in html_text
    assert "<script>evil()" not in html_text
    assert secret not in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None


# --------------------------------------------------------------------------- rendering


def test_render_calibration_html_offline_charts_and_badges() -> None:
    report = _report()
    html_text = render_calibration_html(report, title="Calibration dashboard")

    assert html_text.startswith("<!DOCTYPE html>")
    assert "<style>" in html_text
    assert "<svg" in html_text
    assert html_text.count("<svg") >= 3
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script" not in html_text.lower()
    assert "MEASURED" in html_text
    assert "SIMULATED" in html_text
    assert "Before" in html_text and "After" in html_text
    assert "badge fit" in html_text and "badge holdout" in html_text
    assert "PASS" in html_text
    assert "Holdout c2" in html_text
    assert "measured-m5-q4-0.5b" in html_text
    assert "measured-m5-q4-0.5b-v2" in html_text
    assert "62.50%" in html_text and "2.10%" in html_text
    assert "58.00%" in html_text and "3.40%" in html_text
    assert "140.00%" in html_text and "6.50%" in html_text
    assert "Optimization evaluations" in html_text
    assert ">24<" in html_text
    assert "decodeFlopsPerSecond" in html_text
    assert "-60.00%" in html_text and "+946.51%" in html_text
    assert "id: &#x27;measured-m5-q4-0.5b-v2&#x27;," in html_text
    assert "sample failure" in html_text
    assert "sample note" in html_text
    assert "qwen2.5-0.5b-instruct-q4_k_m" in html_text
    assert "Absolute relative error convergence" in html_text
    assert "TTFT P95 vs concurrency" in html_text


def test_render_calibration_html_fail_gate_and_empty_steps() -> None:
    report = _report(passed=False, include_steps=False)
    html_text = render_calibration_html(report)

    assert "FAIL" in html_text
    assert "badge fail" in html_text
    assert "No concurrency ladder data recorded." in html_text
    assert "No error convergence data available" in html_text
    assert "No throughput curve data available" in html_text
    assert "No TTFT P95 curve data available" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None


def test_render_calibration_html_xss_escaping_and_secret_redaction() -> None:
    secret = "sk-v8c-unsafe&<key>\"'"
    xss = "<script>alert('xss')</script>"
    report = _report(secret=secret)
    report.provenance = _provenance(model=f"model-{xss}-{secret}")
    report.param_changes[0].name = f"param-{xss}-{secret}"
    report.ts_profile_snippet = f"// {xss} {secret}\nconst x = '<img src=x onerror=evil()>';"
    report.failures = [f"failure {xss} {secret}"]
    report.notes = [f"note {xss} <b>bold</b> {secret}"]

    html_text = render_calibration_html(
        report,
        title=f"Title <script>alert(1)</script> {secret}",
        api_key=secret,
    )

    assert html_text.startswith("<!DOCTYPE html>")
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script>alert" not in html_text
    assert "<script>alert(1)" not in html_text
    assert "<b>bold</b>" not in html_text
    assert "<img src=x onerror=evil()>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "&lt;img src=x onerror=evil()&gt;" in html_text
    assert "&lt;b&gt;bold&lt;/b&gt;" in html_text
    assert secret not in html_text
    assert "***" in html_text


def test_empty_api_key_does_not_redact() -> None:
    report = _report()
    html_text = render_calibration_html(report, api_key="")
    assert "Optimization evaluations" in html_text
    assert "***" not in html_text


def test_render_rejects_wrong_report_type() -> None:
    with pytest.raises(TypeError):
        render_calibration_html({"not": "a report"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        render_calibration_html(_parity(after=False, title="before"))  # type: ignore[arg-type]
