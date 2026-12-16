"""CLI integration tests for V6 subcommands (`report` and `ci-gate`)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infer_bench import cli
from infer_bench.schemas import (
    BenchmarkReport,
    LatencyStats,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
)


def _make_sweep_payload(*, passed_step: bool, secret: str) -> dict[str, object]:
    stats = LatencyStats(count=4, mean=20.0, p50=18.0, p95=25.0, p99=30.0, min=10.0, max=32.0)
    bench = BenchmarkReport(
        scenario="v6-cli-knee",
        target_url="http://127.0.0.1:8080",
        total_requests=4,
        completed_requests=4 if passed_step else 0,
        failed_requests=0 if passed_step else 4,
        error_rate=0.0 if passed_step else 1.0,
        duration_s=0.5,
        rps=8.0,
        output_tokens_per_sec=640.0 if passed_step else 0.0,
        ttft_ms=stats if passed_step else None,
        itl_ms=stats if passed_step else None,
        e2e_ms=stats if passed_step else None,
        errors={} if passed_step else {"http_500": 4},
    )
    report = SweepReport(
        scenario="v6-cli-knee",
        engine="rust",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1],
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
        stopped_early=False,
        max_safe_concurrency=1 if passed_step else None,
        peak_safe_tok_s=640.0 if passed_step else 0.0,
        steps=[
            SweepStepResult(
                concurrency=1,
                passed=passed_step,
                report=bench,
                failures=[] if passed_step else [f"backend failed with {secret}"],
            )
        ],
    )
    return report.to_dict()


def test_cli_report_renders_dashboard_and_redacts_secret(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v6-cli-report-secret"
    in_path = tmp_path / "sweep.json"
    out_path = tmp_path / "dash" / "index.html"
    in_path.write_text(
        json.dumps(_make_sweep_payload(passed_step=False, secret=secret)),
        encoding="utf-8",
    )

    code = cli.main(
        [
            "report",
            "--input",
            str(in_path),
            "--out",
            str(out_path),
            "--title",
            "V6 Dashboard",
            "--api-key",
            secret,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert out_path.is_file()
    html_text = out_path.read_text(encoding="utf-8")
    assert "<svg" in html_text.lower()
    assert "V6 Dashboard" in html_text
    assert secret not in html_text
    assert secret not in captured.out
    assert "dashboard written to:" in captured.out


def test_cli_report_errors_return_1_single_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"not": "a report"}', encoding="utf-8")
    code = cli.main(["report", "--input", str(bad_path), "--out", str(tmp_path / "out.html")])
    err = capsys.readouterr().err
    assert code == 1
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_cli_ci_gate_exit_codes_exports_and_redacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v6-cli-gate-secret"
    pass_in = tmp_path / "pass.json"
    pass_in.write_text(
        json.dumps(_make_sweep_payload(passed_step=True, secret=secret)),
        encoding="utf-8",
    )
    junit_pass = tmp_path / "pass.xml"
    md_pass = tmp_path / "pass.md"

    code = cli.main(
        [
            "ci-gate",
            "--input",
            str(pass_in),
            "--junit-out",
            str(junit_pass),
            "--markdown-out",
            str(md_pass),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    summary = json.loads(captured.out)
    assert summary["passed"] is True
    assert ET.fromstring(junit_pass.read_text(encoding="utf-8")).tag == "testsuite"
    assert md_pass.is_file()

    fail_in = tmp_path / "fail.json"
    fail_in.write_text(
        json.dumps(_make_sweep_payload(passed_step=False, secret=secret)),
        encoding="utf-8",
    )
    junit_fail = tmp_path / "fail.xml"
    md_fail = tmp_path / "fail.md"
    code = cli.main(
        [
            "ci-gate",
            "--input",
            str(fail_in),
            "--junit-out",
            str(junit_fail),
            "--markdown-out",
            str(md_fail),
            "--api-key",
            secret,
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    for blob in (
        captured.out,
        captured.err,
        junit_fail.read_text(encoding="utf-8"),
        md_fail.read_text(encoding="utf-8"),
    ):
        assert secret not in blob

    # Usage errors must also redact misplaced api_key and return 1.
    code = cli.main(["ci-gate", "--api-key", secret, "--bogus-flag"])
    err = capsys.readouterr().err
    assert code == 1
    assert secret not in err
    assert "Traceback" not in err
