"""Unit tests for V7C: offline Real vs Sim parity HTML/SVG dashboard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from infer_bench.parity_dashboard import (
    detect_parity_report,
    load_parity_report,
    render_parity_html,
    write_parity_html,
)
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    LatencyStats,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    RequestTraceRecord,
    SimSummarySnapshot,
    TraceProvenance,
)

pytestmark = pytest.mark.v7_dashboard

SECRET = "sk-v7c-unit-secret-321"

EXTERNAL_ASSET_RE = re.compile(
    r"""(?:<script[^>]+src=|<link[^>]+href=|@import\s+url\()\s*['"]?https?://""",
    re.IGNORECASE,
)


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


def _provenance() -> TraceProvenance:
    return TraceProvenance(
        source="measured",
        runtime="llama-server",
        runtime_version="1.1.1",
        model="qwen2.5-0.5b-instruct-q4_k_m",
        model_sha256="deadbeef" * 8,
        server_args={"parallel": 8, "ctx_size": 16384},
        temperature=0.0,
        cache_prompt=True,
        ttft_mode="first_non_empty",
    )


def _trace(*, secret: str = "", include_requests: bool = True) -> BenchmarkTrace:
    target_url = f"http://127.0.0.1:8099?token={secret}" if secret else "http://127.0.0.1:8099"
    requests = [
        RequestTraceRecord(
            request_id=f"r{i:02d}",
            arrival_offset_ms=float(i * 15),
            ok=i != 3,
            prompt_tokens=256,
            output_tokens=64,
            cached_tokens=128 if i > 0 else 0,
            ttft_ms=100.0 if i < 2 else 200.0,
            first_content_ms=112.0 if i < 2 else 212.0,
            tpot_ms=10.0 + i,
            itl_ms=[10.0 + i, 12.0],
            e2e_ms=1000.0,
            reasoning_chunks=2,
            content_chunks=6,
            prefix_group="shared" if i > 0 else "unique",
            prefix_tokens=128 if i > 0 else None,
            error_type="stream_disconnect" if i == 3 else None,
            status_code=200 if i != 3 else None,
        )
        for i in range(4)
    ]
    report = BenchmarkReport(
        scenario=f"burst-{secret}" if secret else "burst",
        target_url=target_url,
        total_requests=4,
        completed_requests=3,
        failed_requests=1,
        error_rate=0.25,
        duration_s=4.0,
        rps=1.0,
        output_tokens_per_sec=500.0,
        ttft_ms=_stats(100.0, 200.0),
        itl_ms=_stats(8.0, 12.0),
        e2e_ms=_stats(800.0, 1000.0),
        errors={"stream_disconnect": 1},
    )
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=report.scenario,
        target_url=target_url,
        provenance=_provenance(),
        report=report,
        requests=requests if include_requests else [],
    )


def _sim(
    strategy: str = "continuous-batching",
    *,
    makespan_ms: float = 3600.0,
    tok_s: float = 550.0,
    ttft_p50: float = 110.0,
    ttft_p95: float = 210.0,
    tpot_p50: float | None = 10.0,
    e2e_p95: float | None = 950.0,
) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy=strategy,
        simulated=True,
        cost_model_version="measured-m5-q4-0.5b",
        total_requests=4,
        completed_requests=4,
        makespan_ms=makespan_ms,
        rps=4000.0 / makespan_ms,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=12.0,
        e2e_p95_ms=e2e_p95,
        avg_decode_batch_size=3.2,
        prefix_token_hit_rate=0.375,
        kv_peak_physical_blocks=128,
    )


def _single_report(
    *,
    passed: bool = False,
    secret: str = "",
    title: str = 'Burst <script>alert("xss")</script>',
    include_sim: bool = True,
    include_deltas: bool = True,
) -> ParityReport:
    failure = f"makespan_ms err 10.0% > 5.0% ({secret})" if secret else "makespan_ms err 10.0%"
    measured = _trace(secret=secret, include_requests=False).report
    return ParityReport(
        schema_version="1.0",
        kind="single",
        title=title,
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=_provenance(),
        passed=passed,
        rules=ParityRules(max_makespan_err_pct=5.0),
        measured_report=measured,
        simulated_cb=_sim("continuous-batching") if include_sim else None,
        simulated_fcfs=_sim("fcfs", makespan_ms=9000.0, tok_s=220.0) if include_sim else None,
        deltas=(
            [
                ParityMetricDelta("makespan_ms", 4000.0, 3600.0, -400.0, -10.0),
                ParityMetricDelta("ttft_p50_ms", 100.0, 110.0, 10.0, 10.0),
                ParityMetricDelta("tpot_p50_ms", 11.0, None, None, None),
            ]
            if include_deltas
            else []
        ),
        failures=[] if passed else [failure],
        notes=["Single burst comparison aligned on per-request TPOT."],
    )


def _ladder_report(*, passed: bool = True) -> ParityReport:
    return ParityReport(
        schema_version="1.0",
        kind="ladder",
        title='Ladder <img src=x onerror="evil()">',
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version="measured-m5-q4-0.5b",
        provenance=_provenance(),
        passed=passed,
        steps=[
            ParityStepComparison(
                concurrency=1,
                measured_rps=0.4,
                measured_tok_s=227.1,
                measured_ttft_p50_ms=70.0,
                measured_ttft_p95_ms=72.0,
                measured_tpot_p50_ms=4.44,
                measured_e2e_p95_ms=636.0,
                simulated_cb=_sim(tok_s=228.0, ttft_p95=70.0),
            ),
            ParityStepComparison(
                concurrency=8,
                measured_rps=2.1,
                measured_tok_s=762.9,
                measured_ttft_p50_ms=410.0,
                measured_ttft_p95_ms=442.0,
                measured_tpot_p50_ms=9.12,
                measured_e2e_p95_ms=1599.0,
                simulated_cb=_sim(tok_s=1100.0, ttft_p95=320.0),
            ),
            ParityStepComparison(
                concurrency=16,
                measured_rps=1.9,
                measured_tok_s=730.5,
                measured_ttft_p50_ms=700.0,
                measured_ttft_p95_ms=751.0,
                measured_tpot_p50_ms=18.13,
                measured_e2e_p95_ms=3053.0,
                simulated_cb=_sim(tok_s=1308.0, ttft_p95=520.0),
            ),
        ],
        measured_peak_concurrency=8,
        simulated_peak_concurrency=16,
        failures=[] if passed else ["simulated peak differs"],
        notes=["Ladder notes <b>escaped</b>"],
    )


# --------------------------------------------------------------------------- detection


def test_detect_parity_report_accepts_single_and_ladder() -> None:
    assert detect_parity_report(_single_report().to_dict()) is True
    assert detect_parity_report(_ladder_report().to_dict()) is True


def test_detect_parity_report_rejects_other_reports_and_malformed_payloads() -> None:
    benchmark = _trace(include_requests=False).report.to_dict()
    assert detect_parity_report(benchmark) is False
    assert detect_parity_report({"unrelated": 1}) is False
    assert detect_parity_report({"kind": "sweep", "measured_source": "x"}) is False
    assert detect_parity_report(["not", "a", "dict"]) is False  # type: ignore[arg-type]
    assert detect_parity_report(None) is False  # type: ignore[arg-type]

    base = _single_report().to_dict()
    for key in ("measured_source", "simulated_source", "cost_model_version"):
        broken = dict(base)
        broken[key] = ""
        assert detect_parity_report(broken) is False
    broken_prov = dict(base)
    broken_prov["provenance"] = "not-a-mapping"
    assert detect_parity_report(broken_prov) is False


# --------------------------------------------------------------------------- loading/writing


def test_load_parity_report_roundtrip_and_error_paths(tmp_path: Path) -> None:
    for report in (_single_report(), _ladder_report()):
        path = tmp_path / f"{report.kind}.json"
        path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
        loaded = load_parity_report(path)
        assert type(loaded) is ParityReport
        assert loaded.to_dict() == report.to_dict()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_parity_report(bad_json)

    invalid_payload = tmp_path / "invalid.json"
    invalid_payload.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_parity_report(invalid_payload)

    with pytest.raises(FileNotFoundError):
        load_parity_report(tmp_path / "missing.json")


def test_write_parity_html_creates_dirs_writes_utf8_and_validates_trace(tmp_path: Path) -> None:
    secret = "sk-v7c-write-secret"
    trace = _trace(secret=secret)
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace.to_dict()), encoding="utf-8")

    report = _single_report(secret=secret, title="战报 <script>evil()</script>")
    in_path = tmp_path / "single.json"
    in_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False), encoding="utf-8")
    out_path = tmp_path / "deep" / "nested" / "parity.html"

    written = write_parity_html(
        in_path, out_path, trace_path=trace_path, title="标题 <b>x</b>", api_key=secret
    )
    assert written == out_path
    assert out_path.is_file()
    html_text = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "标题" in html_text
    assert "&lt;b&gt;x&lt;/b&gt;" in html_text
    assert "<script>evil()" not in html_text
    assert secret not in html_text
    assert "MEASURED" in html_text and "SIMULATED" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None

    bad_trace = tmp_path / "bad_trace.json"
    bad_trace.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        write_parity_html(in_path, tmp_path / "oops.html", trace_path=bad_trace)

    not_object_trace = tmp_path / "list_trace.json"
    not_object_trace.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        write_parity_html(in_path, tmp_path / "oops2.html", trace_path=not_object_trace)


# --------------------------------------------------------------------------- single report


def test_render_single_report_chart_delta_table_failures_and_escaping() -> None:
    report = _single_report(secret=SECRET)
    html_text = render_parity_html(report, title="Title <script>evil()</script>", api_key=SECRET)

    assert html_text.startswith("<!DOCTYPE html>")
    assert "<style>" in html_text
    assert "<svg" in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script" not in html_text.lower()
    assert "MEASURED" in html_text and "SIMULATED" in html_text
    assert "measured-m5-q4-0.5b" in html_text
    assert "FAIL" in html_text
    assert "badge fail" in html_text
    assert "+10.00%" in html_text and "-10.00%" in html_text
    assert "Title &lt;script&gt;evil()&lt;/script&gt;" in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert "<script>alert" not in html_text
    assert SECRET not in html_text
    assert "***" in html_text
    assert "makespan_ms err 10.0%" in html_text
    assert "Single burst comparison aligned on per-request TPOT." in html_text
    assert "deadbeef" in html_text
    assert "qwen2.5-0.5b-instruct-q4_k_m" in html_text


def test_render_single_report_handles_missing_sim_and_deltas() -> None:
    report = _single_report(
        passed=True,
        include_sim=False,
        include_deltas=False,
        title="no sim",
    )
    report.measured_report = None
    html_text = render_parity_html(report)
    assert "No metric deltas recorded." in html_text
    assert "No measured report attached." in html_text
    assert "No failures recorded." in html_text
    assert ">-<" in html_text
    assert "PASS" in html_text


# --------------------------------------------------------------------------- ladder report


def test_render_ladder_report_curves_peaks_and_tables() -> None:
    report = _ladder_report(passed=False)
    html_text = render_parity_html(report, api_key=SECRET)

    assert html_text.startswith("<!DOCTYPE html>")
    assert EXTERNAL_ASSET_RE.search(html_text) is None
    assert "<script" not in html_text.lower()
    assert "<svg" in html_text
    assert "762.9" in html_text
    assert "1308" in html_text
    assert "MEASURED peak concurrency:" in html_text
    assert "SIMULATED peak concurrency:" in html_text
    assert "Peak shift (sim - measured):" in html_text
    assert "+8" in html_text
    assert "measured peak c=8" in html_text
    assert "simulated peak c=16" in html_text
    assert "FAIL" in html_text
    assert "simulated peak differs" in html_text
    assert "Ladder &lt;img src=x onerror=&quot;evil()&quot;&gt;" in html_text
    assert '<img src=x onerror="evil()">' not in html_text
    assert "Ladder notes &lt;b&gt;escaped&lt;/b&gt;" in html_text


def test_render_ladder_report_empty_steps_is_safe() -> None:
    report = _ladder_report()
    report.steps = []
    report.measured_peak_concurrency = None
    report.simulated_peak_concurrency = None
    html_text = render_parity_html(report)
    assert "No ladder steps recorded." in html_text
    assert "No ladder data available" in html_text
    assert "Peak shift (sim - measured):</strong> -" in html_text


# --------------------------------------------------------------------------- trace section


def test_render_with_trace_reasoning_cache_and_request_table() -> None:
    trace = _trace(secret=SECRET)
    report = _single_report(secret=SECRET)
    html_text = render_parity_html(report, trace=trace, api_key=SECRET)

    assert "reasoning" in html_text.lower()
    assert "reasoning_chunks" in html_text
    assert "content_chunks" in html_text
    assert "cached_tokens" in html_text
    assert "Prefix cache hit ratio" in html_text
    assert "r00" in html_text and "r03" in html_text
    assert "stream_disconnect" in html_text
    assert "shared" in html_text and "unique" in html_text
    assert "Trace requests" in html_text
    assert "Per-request trace" in html_text
    assert SECRET not in html_text
    assert EXTERNAL_ASSET_RE.search(html_text) is None


def test_render_with_empty_trace_handles_zero_chunks() -> None:
    trace = _trace(include_requests=False)
    html_text = render_parity_html(_single_report(passed=True), trace=trace)
    assert "No chunk" in html_text or "No data recorded" in html_text
    assert "No per-request trace records." in html_text
    assert "No prefix group data recorded." in html_text


# --------------------------------------------------------------------------- security


def test_xss_and_secret_safety_across_reports_and_special_char_keys() -> None:
    key = "sk-a&b<c>"
    for report in (_single_report(secret=key), _ladder_report()):
        html_text = render_parity_html(
            report,
            trace=_trace(secret=key),
            title="Report <script>evil()</script>",
            api_key=key,
        )
        assert EXTERNAL_ASSET_RE.search(html_text) is None
        assert "<script>alert" not in html_text
        assert "<script>evil()" not in html_text
        assert '<img src=x onerror="evil()">' not in html_text
        assert key not in html_text
        assert "sk-a&amp;b&lt;c&gt;" not in html_text
        assert "***" in html_text
        assert "Report &lt;script&gt;evil()&lt;/script&gt;" in html_text


def test_empty_api_key_is_not_redacted() -> None:
    html_text = render_parity_html(_single_report(passed=True), api_key="")
    assert "No failures recorded." in html_text
    assert "***" not in html_text


def test_render_rejects_wrong_types() -> None:
    with pytest.raises(TypeError):
        render_parity_html({"not": "a report"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        render_parity_html(_single_report(), trace={"not": "a trace"})  # type: ignore[arg-type]
