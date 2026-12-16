"""Locked adversarial acceptance tests for infer-bench v4 (`infer-bench suite`).

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
import textwrap
from pathlib import Path

import pytest

from infer_bench import cli
from infer_bench.engines import discover_engine
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import BenchmarkReport, LatencyStats, MockConfig, SuiteReport
from infer_bench.suite import aggregate_median_report, load_suite

pytestmark = pytest.mark.v4_suite

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fake_executable(path: Path, python_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    impl_path = path.parent / f"{path.name}_impl.py"
    impl_path.write_text(textwrap.dedent(python_body).lstrip(), encoding="utf-8")
    py_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(impl_path))}"
    path.write_text(f'#!/bin/sh\nexec {py_cmd} "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_report(
    *,
    ttft_p95: float | None = 100.0,
    itl_p95: float | None = 20.0,
    e2e_p95: float | None = 200.0,
    tok_s: float = 100.0,
    rps: float = 10.0,
    error_rate: float = 0.0,
    errors: dict[str, int] | None = None,
) -> BenchmarkReport:
    def _stats(p95: float | None) -> LatencyStats | None:
        if p95 is None:
            return None
        return LatencyStats(
            count=4,
            mean=p95 * 0.9,
            p50=p95 * 0.85,
            p95=p95,
            p99=p95 * 1.1,
            min=p95 * 0.5,
            max=p95 * 1.2,
        )

    return BenchmarkReport(
        scenario="v4-case",
        target_url="http://127.0.0.1:8080",
        total_requests=4,
        completed_requests=int(round(4 * (1.0 - error_rate))),
        failed_requests=int(round(4 * error_rate)),
        error_rate=error_rate,
        duration_s=0.4,
        rps=rps,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p95),
        itl_ms=_stats(itl_p95),
        e2e_ms=_stats(e2e_p95),
        errors=dict(errors or {}),
    )


def _write_mini_scenario(path: Path, *, name: str = "suite-mini") -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: mock-llm",
                "num_requests: 3",
                "max_concurrency: 2",
                "max_tokens: 3",
                "timeout_s: 5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_load_suite_validates_schema_and_resolves_relative_paths(tmp_path: Path) -> None:
    cfg = load_suite(REPO_ROOT / "scenarios" / "v4_suite_smoke.yaml")
    assert cfg.name == "v4-suite-smoke"
    assert cfg.engines == ("python",)
    assert cfg.rounds == 2
    assert cfg.warmup_rounds == 1
    assert len(cfg.cases) == 1
    assert cfg.cases[0].name == "smoke"
    assert Path(cfg.cases[0].scenario).is_file()

    scenario_file = _write_mini_scenario(tmp_path / "mini.yaml")
    valid_base = "\n".join(
        [
            "name: bad-check",
            "engines: [python]",
            "rounds: 2",
            "warmup_rounds: 0",
            "cases:",
            "  - name: c1",
            f"    scenario: {scenario_file.name}",
        ]
    )

    bad_payloads: list[str] = [
        valid_base.replace("rounds: 2", "rounds: 0"),
        valid_base.replace("warmup_rounds: 0", "warmup_rounds: -1"),
        valid_base.replace("warmup_rounds: 0", "warmup_rounds: 2"),
        valid_base.replace("engines: [python]", "engines: []"),
        valid_base.replace("engines: [python]", "engines: [gpu]"),
        valid_base + "\nunknown_top_key: 1\n",
        valid_base + "\nrules:\n  max_error_rate: -0.1\n",
        valid_base + f"\n  - name: c1\n    scenario: {scenario_file.name}\n",
        "name: no-cases\nengines: [python]\ncases: []\n",
    ]
    for idx, content in enumerate(bad_payloads):
        bad_path = tmp_path / f"bad_{idx}.yaml"
        bad_path.write_text(content + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_suite(bad_path)


def test_aggregate_median_report_math_and_none_fail_closed() -> None:
    with pytest.raises(ValueError):
        aggregate_median_report([])

    r1 = _make_report(ttft_p95=10.0, itl_p95=2.0, tok_s=100.0, rps=10.0, errors={"http_429": 1})
    r2 = _make_report(ttft_p95=30.0, itl_p95=6.0, tok_s=300.0, rps=30.0, errors={"http_429": 3})
    r3 = _make_report(ttft_p95=20.0, itl_p95=4.0, tok_s=200.0, rps=20.0, errors={"http_429": 2})
    med = aggregate_median_report([r1, r2, r3])
    assert med.ttft_ms is not None and med.ttft_ms.p95 == pytest.approx(20.0)
    assert med.itl_ms is not None and med.itl_ms.p95 == pytest.approx(4.0)
    assert med.output_tokens_per_sec == pytest.approx(200.0)
    assert med.rps == pytest.approx(20.0)
    assert med.errors == {"http_429": 2}

    # Fail-closed: if any measured round has None latency stats, median bucket must be None.
    r_none = _make_report(ttft_p95=None, itl_p95=4.0, tok_s=200.0, rps=20.0)
    med_none = aggregate_median_report([r1, r_none, r3])
    assert med_none.ttft_ms is None
    assert med_none.itl_ms is not None


async def _run_cli_subprocess(
    *args: str, env: dict[str, str] | None = None
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "infer_bench.cli",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    stdout_b, stderr_b = await proc.communicate()
    assert proc.returncode is not None
    return (
        proc.returncode,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def test_cli_suite_runs_multi_round_matrix_and_writes_json_and_markdown(
    tmp_path: Path,
) -> None:
    scenario_path = _write_mini_scenario(tmp_path / "mini.yaml")
    baseline_path = tmp_path / "baseline.json"
    # Very permissive baseline so candidate easily passes.
    baseline_path.write_text(
        json.dumps(_make_report(ttft_p95=500.0, itl_p95=200.0, tok_s=1.0).to_dict(), indent=2),
        encoding="utf-8",
    )

    engines = ["python"]
    if discover_engine("rust").available:
        engines.append("rust")

    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: v4-accept-pass",
                f"engines: [{', '.join(engines)}]",
                "rounds: 2",
                "warmup_rounds: 1",
                "cases:",
                "  - name: mini",
                f"    scenario: {scenario_path.name}",
                f"    baseline: {baseline_path.name}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_pass"

    mock_cfg = MockConfig(ttft_ms=10.0, itl_ms=2.0, default_output_tokens=3)
    async with MockSSEServer(mock_cfg) as server:
        code, stdout, stderr = await _run_cli_subprocess(
            "suite",
            "--config",
            str(suite_yaml),
            "--target",
            server.base_url,
            "--out-dir",
            str(out_dir),
        )
        assert code == 0, f"stdout={stdout}\nstderr={stderr}"

    summary_path = out_dir / "summary.json"
    markdown_path = out_dir / "report.md"
    assert summary_path.is_file()
    assert markdown_path.is_file()

    report = SuiteReport.from_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    assert report.name == "v4-accept-pass"
    assert report.passed is True
    assert report.engines == engines
    assert report.rounds == 2
    assert report.warmup_rounds == 1
    assert len(report.results) == len(engines)
    for cell in report.results:
        assert cell.passed is True
        assert cell.rounds_total == 2
        assert cell.rounds_measured == 1
        assert cell.median_report is not None
        assert cell.compare is not None and cell.compare.passed is True
        assert len(cell.report_paths) == 2
        for raw_path in cell.report_paths:
            assert Path(raw_path).is_file()

    md = markdown_path.read_text(encoding="utf-8")
    assert "v4-accept-pass" in md
    assert "mini" in md
    assert "PASS" in md
    for eng in engines:
        assert eng in md


async def test_cli_suite_returns_2_on_slo_regression_and_1_on_config_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_mini_scenario(tmp_path / "mini.yaml")
    tight_baseline = tmp_path / "tight_baseline.json"
    tight_baseline.write_text(
        json.dumps(_make_report(ttft_p95=0.5, itl_p95=0.1, tok_s=100000.0).to_dict(), indent=2),
        encoding="utf-8",
    )

    suite_yaml = tmp_path / "suite_reg.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: v4-accept-regress",
                "engines: [python]",
                "rounds: 1",
                "warmup_rounds: 0",
                "rules:",
                "  max_ttft_p95_pct: 5.0",
                "cases:",
                "  - name: tight",
                f"    scenario: {scenario_path.name}",
                f"    baseline: {tight_baseline.name}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_reg"

    mock_cfg = MockConfig(ttft_ms=15.0, itl_ms=2.0, default_output_tokens=3)
    async with MockSSEServer(mock_cfg) as server:
        code, stdout, stderr = await _run_cli_subprocess(
            "suite",
            "--config",
            str(suite_yaml),
            "--target",
            server.base_url,
            "--out-dir",
            str(out_dir),
        )
        assert code == 2, f"stdout={stdout}\nstderr={stderr}"

    report = SuiteReport.from_dict(
        json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    )
    assert report.passed is False
    assert report.results[0].passed is False
    assert report.results[0].failures
    assert "FAIL" in (out_dir / "report.md").read_text(encoding="utf-8")

    # Config / usage errors must return 1 without traceback.
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(tmp_path / "absent.yaml"),
                "--target",
                "http://127.0.0.1:1",
                "--out-dir",
                str(tmp_path / "o1"),
            ]
        )
        == 1
    )
    assert "Traceback" not in capsys.readouterr().err

    # Missing target in both YAML and CLI.
    assert cli.main(["suite", "--config", str(suite_yaml), "--out-dir", str(tmp_path / "o2")]) == 1
    assert "Traceback" not in capsys.readouterr().err

    # Missing explicit engine fails closed with exit 1 and build hint.
    cpp_suite = tmp_path / "cpp_suite.yaml"
    cpp_suite.write_text(
        "\n".join(
            [
                "name: v4-missing-cpp",
                "engines: [cpp]",
                "cases:",
                f"  - name: c1\n    scenario: {scenario_path.name}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(cpp_suite),
                "--target",
                "http://127.0.0.1:1",
                "--out-dir",
                str(tmp_path / "o3"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "make -C engines/cpp" in err
    assert "Traceback" not in err

    # Missing baseline JSON file fails with exit 1.
    missing_base_suite = tmp_path / "missing_base.yaml"
    missing_base_suite.write_text(
        "\n".join(
            [
                "name: v4-missing-base",
                "engines: [python]",
                "cases:",
                f"  - name: c1\n    scenario: {scenario_path.name}\n    baseline: nope.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(missing_base_suite),
                "--target",
                "http://127.0.0.1:1",
                "--out-dir",
                str(tmp_path / "o4"),
            ]
        )
        == 1
    )
    assert "Traceback" not in capsys.readouterr().err


async def test_cli_suite_redacts_api_key_on_engine_failure(tmp_path: Path) -> None:
    scenario_path = _write_mini_scenario(tmp_path / "mini.yaml")
    secret = "sk-v4-suite-secret-999"
    fail_rs = _make_fake_executable(
        tmp_path / "fail_rs",
        f"""
        import sys
        sys.stderr.write("auth rejected for {secret}\\n")
        raise SystemExit(1)
        """,
    )
    suite_yaml = tmp_path / "fail_suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: v4-redact",
                "engines: [rust]",
                "rounds: 1",
                "warmup_rounds: 0",
                "cases:",
                f"  - name: c1\n    scenario: {scenario_path.name}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_redact"

    env = {**os.environ, "INFER_BENCH_RUST_BIN": str(fail_rs)}
    code, stdout, stderr = await _run_cli_subprocess(
        "suite",
        "--config",
        str(suite_yaml),
        "--target",
        "http://127.0.0.1:1",
        "--out-dir",
        str(out_dir),
        "--api-key",
        secret,
        env=env,
    )
    assert code == 2, f"stdout={stdout}\nstderr={stderr}"
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    for blob in (stdout, stderr, summary_text, md_text):
        assert secret not in blob
    report = SuiteReport.from_dict(json.loads(summary_text))
    assert report.passed is False
    assert report.results[0].passed is False
    assert report.results[0].failures
