"""Locked adversarial acceptance tests for infer-bench v6 (V6A / V6B / V6C).

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infer_bench.ci_gate import (
    evaluate_ci_gate,
    export_ci_gate,
    render_github_summary,
    render_junit_xml,
)
from infer_bench.dashboard import (
    detect_report_kind,
    load_report_artifact,
    render_dashboard_html,
    write_dashboard_html,
)
from infer_bench.dataset import (
    classify_length_bucket,
    extract_reasoning_split,
    load_jsonl_dataset,
    sample_dataset,
)
from infer_bench.schemas import (
    BenchmarkReport,
    CiGateSummary,
    LatencyStats,
    SuiteCaseResult,
    SuiteReport,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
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


def _sample_run_report(
    *,
    scenario: str = "chat-short",
    ttft_p95: float = 42.0,
    tok_s: float = 1200.0,
    error_rate: float = 0.0,
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        total_requests=20,
        completed_requests=int(round(20 * (1.0 - error_rate))),
        failed_requests=int(round(20 * error_rate)),
        error_rate=error_rate,
        duration_s=1.0,
        rps=20.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p95),
        itl_ms=_stats(6.5),
        e2e_ms=_stats(140.0),
        errors={} if error_rate == 0.0 else {"http_429": 2},
    )


def _sample_suite_report(*, secret: str = "") -> SuiteReport:
    fail_msg = f"ttft_p95 regressed (token {secret})" if secret else "ttft_p95 regressed"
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
                rounds_total=3,
                rounds_measured=2,
                passed=True,
                median_report=_sample_run_report(scenario="short", ttft_p95=30.0, tok_s=900.0),
                failures=[],
            ),
            SuiteCaseResult(
                case="short",
                engine="rust",
                rounds_total=3,
                rounds_measured=2,
                passed=False,
                median_report=_sample_run_report(
                    scenario="short", ttft_p95=95.0, tok_s=1500.0, error_rate=0.1
                ),
                failures=[fail_msg],
            ),
        ],
    )


def _sample_sweep_report(*, secret: str = "") -> SweepReport:
    fail_msg = f"TTFT P95 exceeded limit ({secret})" if secret else "TTFT P95 exceeded limit"
    return SweepReport(
        scenario="knee-<b>test</b>",
        engine="rust",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 4, 8],
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
        stopped_early=True,
        max_safe_concurrency=4,
        peak_safe_tok_s=2400.0,
        steps=[
            SweepStepResult(
                concurrency=1,
                passed=True,
                report=_sample_run_report(scenario="knee", ttft_p95=20.0, tok_s=800.0),
            ),
            SweepStepResult(
                concurrency=4,
                passed=True,
                report=_sample_run_report(scenario="knee", ttft_p95=45.0, tok_s=2400.0),
            ),
            SweepStepResult(
                concurrency=8,
                passed=False,
                report=_sample_run_report(scenario="knee", ttft_p95=120.0, tok_s=2100.0),
                failures=[fail_msg],
            ),
        ],
    )


# --------------------------------------------------------------------------- V6A (pi)


@pytest.mark.v6_dashboard
def test_v6a_dashboard_detects_renders_all_three_reports_offline_and_escapes_xss(
    tmp_path: Path,
) -> None:
    secret = "sk-v6a-dashboard-secret-999"
    run_rep = _sample_run_report(scenario='<img src=x onerror="alert(1)">')
    suite_rep = _sample_suite_report(secret=secret)
    sweep_rep = _sample_sweep_report(secret=secret)

    assert detect_report_kind(run_rep.to_dict()) == "run"
    assert detect_report_kind(suite_rep.to_dict()) == "suite"
    assert detect_report_kind(sweep_rep.to_dict()) == "sweep"
    with pytest.raises(ValueError):
        detect_report_kind({"hello": "world"})

    external_asset_re = re.compile(
        r"""(?:<script[^>]+src=|<link[^>]+href=|@import\s+url\()\s*['"]?https?://""",
        re.IGNORECASE,
    )

    for expected_kind, report in (
        ("run", run_rep),
        ("suite", suite_rep),
        ("sweep", sweep_rep),
    ):
        in_path = tmp_path / f"{expected_kind}.json"
        out_path = tmp_path / "nested" / f"{expected_kind}.html"
        in_path.write_text(json.dumps(report.to_dict()), encoding="utf-8")

        loaded_kind, loaded_report = load_report_artifact(in_path)
        assert loaded_kind == expected_kind
        assert type(loaded_report) is type(report)

        written = write_dashboard_html(
            in_path,
            out_path,
            title='Report <script>evil()</script>',
            api_key=secret,
        )
        assert written == out_path
        html_text = out_path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html_text or "<!doctype html>" in html_text
        assert "<svg" in html_text.lower()
        assert external_asset_re.search(html_text) is None
        assert "<script>alert" not in html_text
        assert "<script>evil()" not in html_text
        assert '<img src=x onerror="alert(1)">' not in html_text
        assert secret not in html_text

    # Sweep HTML specifically surfaces knee metrics and PASS/FAIL status.
    sweep_html = render_dashboard_html(sweep_rep, api_key=secret)
    assert "2400" in sweep_html
    assert "PASS" in sweep_html and "FAIL" in sweep_html


# --------------------------------------------------------------------------- V6B (Claude Code)


@pytest.mark.v6_dataset
def test_v6b_dataset_loads_mixed_formats_buckets_samples_and_splits_reasoning(
    tmp_path: Path,
) -> None:
    assert classify_length_bucket(0) == "short"
    assert classify_length_bucket(256) == "short"
    assert classify_length_bucket(257) == "medium"
    assert classify_length_bucket(1024) == "medium"
    assert classify_length_bucket(1025) == "long"
    for bad in (-1,):
        with pytest.raises(ValueError):
            classify_length_bucket(bad)
    with pytest.raises(ValueError):
        classify_length_bucket(10, short_max=500, medium_max=200)

    jsonl_path = tmp_path / "mixed.jsonl"
    lines = [
        json.dumps(
            {
                "id": "oa-1",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Explain KV cache."}],
                    },
                ],
            }
        ),
        "",
        json.dumps(
            {
                "id": "sg-2",
                "conversations": [
                    {"from": "system", "value": "Helpful assistant"},
                    {"from": "human", "value": "M" * 400},
                ],
            }
        ),
        json.dumps({"prompt": "L" * 1200}),
        "{not valid json",
    ]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Strict mode rejects malformed lines with ValueError.
    with pytest.raises(ValueError):
        load_jsonl_dataset(jsonl_path, skip_invalid=False)

    # Permissive mode skips malformed line and summarizes buckets.
    samples, summary = load_jsonl_dataset(jsonl_path, skip_invalid=True)
    assert len(samples) == 3
    assert summary.valid_samples == 3
    assert summary.skipped_lines == 1
    assert summary.bucket_counts == {"short": 1, "medium": 1, "long": 1}
    assert samples[0].sample_id == "oa-1"
    assert samples[0].system_prompt == "Be terse."
    assert samples[0].prompt == "Explain KV cache."
    assert samples[0].source_format == "openai"
    assert samples[1].source_format == "sharegpt"
    assert samples[1].bucket == "medium"
    assert samples[2].source_format == "prompt"
    assert samples[2].bucket == "long"

    # Deterministic sampling with shared prefix and no input mutation.
    orig_prompts = [s.prompt for s in samples]
    draw_a = sample_dataset(
        samples,
        count=6,
        seed=123,
        shared_prefix_ratio=0.5,
        shared_prefix="[SHARED_CTX] ",
    )
    draw_b = sample_dataset(
        samples,
        count=6,
        seed=123,
        shared_prefix_ratio=0.5,
        shared_prefix="[SHARED_CTX] ",
    )
    assert [s.to_dict() for s in draw_a] == [s.to_dict() for s in draw_b]
    assert [s.prompt for s in samples] == orig_prompts
    assert sum(1 for s in draw_a if s.prefix_group == "shared") == 3
    assert all(
        s.prompt.startswith("[SHARED_CTX] ")
        for s in draw_a
        if s.prefix_group == "shared"
    )

    # Reasoning + content SSE delta splitting (DeepSeek-R1/v4 + fallback + usage chunk).
    split = extract_reasoning_split(
        [
            {"choices": [{"delta": {"reasoning_content": "Step 1. "}}]},
            {"choices": [{"delta": {"reasoning": "Step 2."}}]},
            {"choices": [{"delta": {"content": "Final "}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [], "usage": {"completion_tokens": 4}},
            {"choices": [{"delta": {"content": None, "reasoning_content": None}}]},
        ]
    )
    assert split.reasoning_text == "Step 1. Step 2."
    assert split.content_text == "Final answer"
    assert split.reasoning_chunks == 2
    assert split.content_chunks == 2


# --------------------------------------------------------------------------- V6C (Codex CLI)


@pytest.mark.v6_ci_gate
def test_v6c_ci_gate_exports_valid_junit_xml_github_md_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    secret = "sk-v6c-gate-secret-555"
    compare_payload = {
        "passed": False,
        "failures": [f"TTFT P95 regressed\x00 with {secret} | pipe"],
        "metrics": {"ttft_p95_ms": {"baseline": 40.0, "candidate": 90.0}},
    }
    suite_payload = _sample_suite_report(secret=secret).to_dict()
    sweep_payload = _sample_sweep_report(secret=secret).to_dict()

    with pytest.raises(ValueError):
        evaluate_ci_gate({"unknown": 123})

    for expected_kind, payload in (
        ("compare", compare_payload),
        ("suite", suite_payload),
        ("sweep", sweep_payload),
    ):
        in_path = tmp_path / f"{expected_kind}.json"
        junit_path = tmp_path / f"{expected_kind}.xml"
        md_path = tmp_path / f"{expected_kind}.md"
        in_path.write_text(json.dumps(payload), encoding="utf-8")

        summary = export_ci_gate(
            in_path,
            junit_out=junit_path,
            markdown_out=md_path,
            api_key=secret,
        )
        assert isinstance(summary, CiGateSummary)
        assert summary.kind == expected_kind
        assert summary.junit_xml_path == str(junit_path)
        assert summary.markdown_path == str(md_path)

        xml_text = junit_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")
        assert secret not in xml_text
        assert secret not in md_text
        assert secret not in json.dumps(summary.to_dict())

        # JUnit XML must strictly parse with ElementTree and reflect failures.
        root = ET.fromstring(xml_text)
        assert root.tag in ("testsuite", "testsuites")
        testcases = root.findall(".//testcase")
        assert len(testcases) >= 1
        assert len(root.findall(".//failure")) == summary.failed_checks

        # Direct render helpers agree and also redact.
        assert secret not in render_junit_xml(summary, payload, api_key=secret)
        assert secret not in render_github_summary(summary, payload, api_key=secret)


@pytest.mark.v6_ci_gate
def test_v6c_e2e_redteam_script_passes_and_writes_json(tmp_path: Path) -> None:
    json_out = tmp_path / "redteam.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/v6_e2e_redteam.py",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    names = {item["name"] for item in data["checks"]}
    assert {
        "secret_leak_audit",
        "malicious_config_rejection",
        "sweep_stop_and_no_safe_contract",
        "ci_gate_roundtrip_audit",
    }.issubset(names)
    assert all(item["passed"] is True for item in data["checks"])
