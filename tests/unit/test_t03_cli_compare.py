"""Unit tests for T03: SLO regression comparator and the argparse CLI entrypoint."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from infer_bench import cli
from infer_bench.compare import (
    ERROR_RATE_KEY,
    ITL_P95_KEY,
    THROUGHPUT_KEY,
    TTFT_P95_KEY,
    compare_reports,
)
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import BenchmarkReport, CompareRules, LatencyStats, MockConfig

pytestmark = pytest.mark.t03

TOTAL_REQUESTS = 100


# --------------------------------------------------------------------------- helpers


def _latency(p95: float, count: int = TOTAL_REQUESTS) -> LatencyStats:
    return LatencyStats(
        count=count,
        mean=p95,
        p50=p95,
        p95=p95,
        p99=p95 + 5.0,
        min=p95 / 2.0,
        max=p95 * 1.5,
    )


def _report(
    *,
    ttft_p95: float | None = 100.0,
    itl_p95: float | None = 25.0,
    tok_s: float = 200.0,
    error_rate: float = 0.0,
    scenario: str = "cmp",
) -> BenchmarkReport:
    failed = int(TOTAL_REQUESTS * error_rate)
    return BenchmarkReport(
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        total_requests=TOTAL_REQUESTS,
        completed_requests=TOTAL_REQUESTS - failed,
        failed_requests=failed,
        error_rate=error_rate,
        duration_s=10.0,
        rps=10.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=None if ttft_p95 is None else _latency(ttft_p95),
        itl_ms=None if itl_p95 is None else _latency(itl_p95),
        e2e_ms=_latency(200.0),
    )


def _write_report(path: Path, report: BenchmarkReport) -> Path:
    path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    return path


def _rules(**overrides: Any) -> CompareRules:
    return CompareRules(**overrides)


# --------------------------------------------------------------------------- compare


def test_compare_identical_reports_passes_with_zero_deltas() -> None:
    report = _report()
    result = compare_reports(report, _report(), _rules())

    assert result.passed is True
    assert result.failures == []
    assert result.deltas[TTFT_P95_KEY] == 0.0
    assert result.deltas[ITL_P95_KEY] == 0.0
    assert result.deltas[THROUGHPUT_KEY] == 0.0
    # Not -0.0: a signed zero would render as "-0.00%" in stdout/reports.
    assert math.copysign(1.0, result.deltas[THROUGHPUT_KEY]) == 1.0
    assert result.deltas[ERROR_RATE_KEY] == 0.0


def test_compare_within_thresholds_passes_and_signs_deltas_as_degradation() -> None:
    baseline = _report(ttft_p95=100.0, itl_p95=25.0, tok_s=200.0)
    candidate = _report(ttft_p95=105.0, itl_p95=26.0, tok_s=195.0)
    result = compare_reports(baseline, candidate, _rules())

    assert result.passed is True, result.failures
    assert result.deltas[TTFT_P95_KEY] == pytest.approx(5.0)
    assert result.deltas[ITL_P95_KEY] == pytest.approx(4.0)
    # Throughput fell by 2.5% -> positive delta means "worse".
    assert result.deltas[THROUGHPUT_KEY] == pytest.approx(2.5)


def test_compare_at_exact_thresholds_still_passes() -> None:
    baseline = _report(ttft_p95=100.0, itl_p95=20.0, tok_s=200.0, error_rate=0.0)
    candidate = _report(ttft_p95=115.0, itl_p95=23.0, tok_s=180.0, error_rate=0.01)
    result = compare_reports(
        baseline,
        candidate,
        _rules(
            max_ttft_p95_pct=15.0,
            max_itl_p95_pct=15.0,
            max_throughput_drop_pct=10.0,
            max_error_rate=0.01,
        ),
    )

    assert result.deltas[TTFT_P95_KEY] == 15.0
    assert result.deltas[ITL_P95_KEY] == 15.0
    assert result.deltas[THROUGHPUT_KEY] == 10.0
    assert result.deltas[ERROR_RATE_KEY] == 0.01
    assert result.passed is True, result.failures


def test_compare_ttft_p95_regression_fails_with_readable_reason() -> None:
    result = compare_reports(_report(ttft_p95=100.0), _report(ttft_p95=140.0), _rules())

    assert result.passed is False
    assert len(result.failures) == 1
    assert result.deltas[TTFT_P95_KEY] == pytest.approx(40.0)
    assert "TTFT P95" in result.failures[0]
    assert "140.00" in result.failures[0]
    assert "15.00" in result.failures[0]


def test_compare_itl_p95_regression_fails() -> None:
    result = compare_reports(_report(itl_p95=20.0), _report(itl_p95=30.0), _rules())

    assert result.passed is False
    assert len(result.failures) == 1
    assert "ITL P95" in result.failures[0]
    assert result.deltas[ITL_P95_KEY] == pytest.approx(50.0)


def test_compare_throughput_growth_is_not_a_regression() -> None:
    # Double the throughput: the drop percent must go negative (improvement), never fail.
    result = compare_reports(_report(tok_s=200.0), _report(tok_s=400.0), _rules())

    assert result.passed is True, result.failures
    assert result.deltas[THROUGHPUT_KEY] == pytest.approx(-100.0)
    assert not any("throughput" in failure for failure in result.failures)


def test_compare_throughput_drop_beyond_limit_fails() -> None:
    result = compare_reports(_report(tok_s=200.0), _report(tok_s=150.0), _rules())

    assert result.passed is False
    assert result.deltas[THROUGHPUT_KEY] == pytest.approx(25.0)
    assert "throughput drop" in result.failures[0]
    assert "25.00" in result.failures[0]


def test_compare_error_rate_above_limit_fails() -> None:
    result = compare_reports(_report(error_rate=0.0), _report(error_rate=0.05), _rules())

    assert result.passed is False
    assert result.deltas[ERROR_RATE_KEY] == 0.05
    assert any("error_rate" in failure for failure in result.failures)


def test_compare_missing_baseline_ttft_fails_closed() -> None:
    result = compare_reports(_report(ttft_p95=None), _report(ttft_p95=100.0), _rules())

    assert result.passed is False
    assert math.isinf(result.deltas[TTFT_P95_KEY])
    assert len(result.failures) == 1
    assert "baseline" in result.failures[0]
    assert "ttft_ms" in result.failures[0]


def test_compare_missing_candidate_itl_fails_closed() -> None:
    result = compare_reports(_report(itl_p95=25.0), _report(itl_p95=None), _rules())

    assert result.passed is False
    assert math.isinf(result.deltas[ITL_P95_KEY])
    assert "candidate" in result.failures[0]
    assert "itl_ms" in result.failures[0]


def test_compare_missing_both_sides_reports_both_are_missing() -> None:
    result = compare_reports(_report(ttft_p95=None), _report(ttft_p95=None), _rules())

    assert result.passed is False
    assert "baseline and candidate" in result.failures[0]


def test_compare_zero_baseline_latency_does_not_divide_by_zero() -> None:
    unchanged = compare_reports(_report(ttft_p95=0.0), _report(ttft_p95=0.0), _rules())
    assert unchanged.passed is True
    assert unchanged.deltas[TTFT_P95_KEY] == 0.0

    regressed = compare_reports(_report(ttft_p95=0.0), _report(ttft_p95=5.0), _rules())
    assert regressed.passed is False
    assert math.isinf(regressed.deltas[TTFT_P95_KEY])
    assert "TTFT P95" in regressed.failures[0]
    assert "+inf" in regressed.failures[0]


def test_compare_zero_baseline_throughput_does_not_divide_by_zero() -> None:
    unchanged = compare_reports(_report(tok_s=0.0), _report(tok_s=0.0), _rules())
    assert unchanged.passed is True
    assert unchanged.deltas[THROUGHPUT_KEY] == 0.0

    improved = compare_reports(_report(tok_s=0.0), _report(tok_s=120.0), _rules())
    assert improved.passed is True, improved.failures
    assert math.isinf(improved.deltas[THROUGHPUT_KEY])
    assert improved.deltas[THROUGHPUT_KEY] < 0.0


def test_compare_records_every_failure_at_once() -> None:
    baseline = _report(ttft_p95=100.0, itl_p95=20.0, tok_s=200.0, error_rate=0.0)
    candidate = _report(ttft_p95=200.0, itl_p95=40.0, tok_s=100.0, error_rate=0.2)
    result = compare_reports(baseline, candidate, _rules())

    assert result.passed is False
    assert len(result.failures) == 4
    labels = " ".join(result.failures)
    for expected in ("TTFT P95", "ITL P95", "throughput drop", "error_rate"):
        assert expected in labels
    assert set(result.deltas) == {
        TTFT_P95_KEY,
        ITL_P95_KEY,
        THROUGHPUT_KEY,
        ERROR_RATE_KEY,
    }


# --------------------------------------------------------------------------- parser


def test_parser_uses_spec_defaults_for_mock() -> None:
    args = cli.build_parser().parse_args(["mock"])

    assert args.command == "mock"
    assert args.host == "127.0.0.1"
    assert args.port == 8080
    assert args.ttft_ms == 80.0
    assert args.itl_ms == 20.0
    assert args.output_tokens == 8
    assert args.prefix_factor == 0.25
    assert args.fail_rate == 0.0
    assert args.disconnect_after_tokens is None


def test_parser_accepts_mock_overrides() -> None:
    args = cli.build_parser().parse_args(
        [
            "mock",
            "--host",
            "0.0.0.0",
            "--port",
            "9999",
            "--ttft-ms",
            "5",
            "--itl-ms",
            "1",
            "--output-tokens",
            "3",
            "--prefix-factor",
            "0.5",
            "--fail-rate",
            "0.25",
            "--disconnect-after-tokens",
            "2",
        ]
    )

    config = cli._mock_config(args)
    assert config.host == "0.0.0.0"
    assert config.port == 9999
    assert config.ttft_ms == 5.0
    assert config.itl_ms == 1.0
    assert config.default_output_tokens == 3
    assert config.prefix_cache_ttft_factor == 0.5
    assert config.fail_rate == 0.25
    assert config.disconnect_after_tokens == 2


def test_parser_compare_defaults_match_spec() -> None:
    args = cli.build_parser().parse_args(["compare", "a.json", "b.json"])

    assert args.command == "compare"
    assert (args.baseline, args.candidate) == ("a.json", "b.json")
    assert args.max_ttft_p95_pct == 15.0
    assert args.max_itl_p95_pct == 15.0
    assert args.max_throughput_drop_pct == 10.0
    assert args.max_error_rate == 0.01


@pytest.mark.parametrize("argv", [[], ["bogus"], ["compare"], ["run"], ["mock", "--port", "abc"]])
def test_usage_errors_return_1_without_systemexit(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "error" in captured.err
    assert "Traceback" not in captured.err


# --------------------------------------------------------------------------- compare CLI


def test_cli_compare_passing_candidate_returns_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _write_report(tmp_path / "base.json", _report(ttft_p95=100.0, tok_s=200.0))
    candidate = _write_report(tmp_path / "cand.json", _report(ttft_p95=105.0, tok_s=195.0))

    assert cli.main(["compare", str(baseline), str(candidate)]) == 0

    out = capsys.readouterr().out
    assert "SLO gate: PASS" in out
    assert "+5.00%" in out
    assert "-0.00%" not in out


def test_cli_compare_regression_returns_2_and_prints_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _write_report(tmp_path / "base.json", _report(ttft_p95=100.0))
    candidate = _write_report(tmp_path / "cand.json", _report(ttft_p95=140.0))

    assert cli.main(["compare", str(baseline), str(candidate)]) == 2

    out = capsys.readouterr().out
    assert "SLO gate: FAIL" in out
    assert "TTFT P95 regression" in out


def test_cli_compare_throughput_regression_only_returns_2(tmp_path: Path) -> None:
    baseline = _write_report(tmp_path / "base.json", _report(tok_s=200.0))
    candidate = _write_report(tmp_path / "cand.json", _report(tok_s=170.0))

    assert cli.main(["compare", str(baseline), str(candidate)]) == 2


def test_cli_compare_honours_custom_thresholds(tmp_path: Path) -> None:
    baseline = _write_report(tmp_path / "base.json", _report(tok_s=200.0))
    candidate = _write_report(tmp_path / "cand.json", _report(tok_s=170.0))
    argv = ["compare", str(baseline), str(candidate)]

    assert cli.main([*argv, "--max-throughput-drop-pct", "14"]) == 2
    # A 15.00% drop sits exactly on a 15% limit, and limits are inclusive.
    assert cli.main([*argv, "--max-throughput-drop-pct", "15"]) == 0


def test_cli_compare_missing_file_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate = _write_report(tmp_path / "cand.json", _report())

    assert cli.main(["compare", str(tmp_path / "nope.json"), str(candidate)]) == 1

    captured = capsys.readouterr()
    assert "not found" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("content", "expected_fragment"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        ('{"scenario": "only-a-name"}', "missing or invalid field"),
        (
            json.dumps(
                {
                    **_report().to_dict(),
                    "ttft_ms": {"count": "many", "mean": 1, "p50": 1, "p95": 1, "p99": 1},
                }
            ),
            "missing or invalid field",
        ),
    ],
)
def test_cli_compare_invalid_reports_return_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
    expected_fragment: str,
) -> None:
    baseline = _write_report(tmp_path / "base.json", _report())
    broken = tmp_path / "broken.json"
    broken.write_text(content, encoding="utf-8")

    assert cli.main(["compare", str(baseline), str(broken)]) == 1

    captured = capsys.readouterr()
    assert expected_fragment in captured.err
    assert "Traceback" not in captured.err


def test_cli_compare_missing_latency_stats_returns_2(tmp_path: Path) -> None:
    # Nothing was measured on the baseline side: the gate must fail closed, not pass.
    baseline = _write_report(tmp_path / "base.json", _report(ttft_p95=None))
    candidate = _write_report(tmp_path / "cand.json", _report(ttft_p95=100.0))

    assert cli.main(["compare", str(baseline), str(candidate)]) == 2


def test_cli_compare_negative_threshold_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _write_report(tmp_path / "base.json", _report())
    candidate = _write_report(tmp_path / "cand.json", _report())

    argv = ["compare", str(baseline), str(candidate), "--max-error-rate", "-1"]
    assert cli.main(argv) == 1
    assert ">= 0" in capsys.readouterr().err


# --------------------------------------------------------------------------- run CLI


def test_cli_run_missing_scenario_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "run",
        "--scenario",
        str(tmp_path / "absent.yaml"),
        "--target",
        "http://127.0.0.1:1",
        "--out",
        str(tmp_path / "out.json"),
    ]
    assert cli.main(argv) == 1
    assert "not found" in capsys.readouterr().err


def test_cli_run_invalid_scenario_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario = tmp_path / "bad.yaml"
    scenario.write_text("num_requests: 0\n", encoding="utf-8")
    argv = [
        "run",
        "--scenario",
        str(scenario),
        "--target",
        "http://127.0.0.1:1",
        "--out",
        str(tmp_path / "out.json"),
    ]

    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "invalid scenario" in captured.err
    assert "Traceback" not in captured.err


async def test_cli_run_writes_report_into_created_parent_dirs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        "\n".join(
            [
                "name: cli-unit",
                "model: mock-llm",
                "num_requests: 3",
                "max_concurrency: 2",
                "max_tokens: 2",
                "timeout_s: 5.0",
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "nested" / "deeper" / "report.json"

    mock_cfg = MockConfig(ttft_ms=5.0, itl_ms=1.0, default_output_tokens=2)
    async with MockSSEServer(mock_cfg) as server:
        # cli.main() calls asyncio.run(), so it must not execute on the test's event loop.
        code = await asyncio.to_thread(
            cli.main,
            [
                "run",
                "--scenario",
                str(scenario),
                "--target",
                server.base_url,
                "--out",
                str(out_json),
            ],
        )

    assert code == 0
    assert out_json.exists()
    report = BenchmarkReport.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert report.scenario == "cli-unit"
    assert report.total_requests == 3
    assert report.completed_requests == 3
    assert report.failed_requests == 0
    assert report.ttft_ms is not None

    out = capsys.readouterr().out
    assert "ttft_ms" in out
    assert "report written to:" in out
