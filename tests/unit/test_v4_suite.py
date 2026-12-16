"""Unit tests for V4: matrix benchmark suite, reports, and ``suite`` CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from infer_bench import cli, suite
from infer_bench.engines import EngineExecutionError, EngineInfo, EngineUnavailableError
from infer_bench.schemas import (
    BenchmarkReport,
    CompareResult,
    CompareRules,
    LatencyStats,
    SuiteCaseConfig,
    SuiteCaseResult,
    SuiteConfig,
    SuiteReport,
)

pytestmark = pytest.mark.v4_suite


def _latency(p95: float, count: int = 4) -> LatencyStats:
    return LatencyStats(
        count=count,
        mean=p95 * 0.9,
        p50=p95 * 0.85,
        p95=p95,
        p99=p95 * 1.1,
        min=p95 * 0.5,
        max=p95 * 1.2,
    )


def _report(
    *,
    scenario: str = "unit-case",
    target_url: str = "http://127.0.0.1:8080",
    total_requests: int = 4,
    completed_requests: int | None = None,
    failed_requests: int | None = None,
    error_rate: float = 0.0,
    duration_s: float = 0.4,
    rps: float = 10.0,
    output_tokens_per_sec: float = 100.0,
    ttft_p95: float | None = 100.0,
    itl_p95: float | None = 20.0,
    e2e_p95: float | None = 200.0,
    errors: dict[str, int] | None = None,
) -> BenchmarkReport:
    if failed_requests is None:
        failed_requests = int(round(total_requests * error_rate))
    if completed_requests is None:
        completed_requests = total_requests - failed_requests
    return BenchmarkReport(
        scenario=scenario,
        target_url=target_url,
        total_requests=total_requests,
        completed_requests=completed_requests,
        failed_requests=failed_requests,
        error_rate=error_rate,
        duration_s=duration_s,
        rps=rps,
        output_tokens_per_sec=output_tokens_per_sec,
        ttft_ms=None if ttft_p95 is None else _latency(ttft_p95),
        itl_ms=None if itl_p95 is None else _latency(itl_p95),
        e2e_ms=None if e2e_p95 is None else _latency(e2e_p95),
        errors=dict(errors or {}),
    )


def _write_scenario(path: Path, *, name: str = "v4-unit") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _write_report(path: Path, report: BenchmarkReport) -> Path:
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def _suite_text(
    *,
    name: str = "unit-suite",
    engines: str = "[python]",
    rounds: str = "2",
    warmup_rounds: str = "0",
    rules: str = "",
    target: str | None = None,
    cases: str | None = None,
) -> str:
    lines = [f"name: {name}", f"engines: {engines}", f"rounds: {rounds}"]
    lines.append(f"warmup_rounds: {warmup_rounds}")
    if target is not None:
        lines.append(f"target: {target}")
    if rules:
        lines.append("rules:")
        lines.extend(f"  {line}" for line in rules.splitlines())
    lines.append("cases:")
    if cases is None:
        lines.extend(["  - name: c1", "    scenario: mini.yaml"])
    else:
        lines.extend(f"  {line}" for line in cases.splitlines())
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- load_suite


def test_load_suite_resolves_paths_dedupes_engines_and_parses_rules(tmp_path: Path) -> None:
    scenario = _write_scenario(tmp_path / "nested" / "mini.yaml")
    baseline = _write_report(tmp_path / "baseline.json", _report())
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        "\n".join(
            [
                "name: matrix",
                "target: http://127.0.0.1:8080",
                "engines: [cpp, python, cpp, rust]",
                "rounds: 3",
                "warmup_rounds: 1",
                "rules:",
                "  max_ttft_p95_pct: 5",
                "  max_itl_p95_pct: 6.5",
                "  max_throughput_drop_pct: 7",
                "  max_error_rate: 0",
                "cases:",
                "  - name: smoke",
                "    scenario: nested/mini.yaml",
                "    baseline: baseline.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = suite.load_suite(suite_path)

    assert config.name == "matrix"
    assert config.target == "http://127.0.0.1:8080"
    assert config.engines == ("cpp", "python", "rust")
    assert config.rounds == 3
    assert config.warmup_rounds == 1
    assert config.rules == CompareRules(
        max_ttft_p95_pct=5.0,
        max_itl_p95_pct=6.5,
        max_throughput_drop_pct=7.0,
        max_error_rate=0.0,
    )
    assert len(config.cases) == 1
    assert config.cases[0].name == "smoke"
    assert Path(config.cases[0].scenario) == scenario.resolve()
    assert Path(config.cases[0].baseline or "") == baseline.resolve()


def test_load_suite_minimal_defaults_and_null_baseline(tmp_path: Path) -> None:
    _write_scenario(tmp_path / "mini.yaml")
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        "\n".join(
            [
                "name: minimal",
                "engines: [python]",
                "rules: null",
                "cases:",
                "  - name: only",
                "    scenario: mini.yaml",
                "    baseline: null",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = suite.load_suite(suite_path)

    assert config.target is None
    assert config.rounds == 1
    assert config.warmup_rounds == 0
    assert config.rules == CompareRules()
    assert config.cases[0].baseline is None


@pytest.mark.parametrize(
    "content",
    [
        "",
        "- not-a-mapping\n",
        "name: [unterminated\n",
        _suite_text(name="''"),
        _suite_text(name="123"),
        _suite_text(target="''"),
        _suite_text(target="123"),
        _suite_text(engines="[]"),
        _suite_text(engines="python"),
        _suite_text(engines="[gpu]"),
        _suite_text(engines="[true]"),
        _suite_text(rounds="true"),
        _suite_text(rounds="0"),
        _suite_text(rounds="1.5"),
        _suite_text(warmup_rounds="true"),
        _suite_text(warmup_rounds="-1"),
        _suite_text(rounds="2", warmup_rounds="2"),
        _suite_text(rules="max_error_rate: -0.1"),
        _suite_text(rules="max_error_rate: true"),
        _suite_text(rules="max_error_rate: .nan"),
        _suite_text(rules="max_ttft_p95_pct: .inf"),
        _suite_text(rules="unknown_rule: 1"),
        _suite_text(cases="[]"),
        _suite_text(cases="not-a-list"),
        _suite_text(cases="- just-a-string"),
        _suite_text(cases="- scenario: mini.yaml"),
        _suite_text(cases="- name: c1"),
        _suite_text(cases="- name: c1\n  scenario: ''"),
        _suite_text(cases="- name: c1\n  scenario: mini.yaml\n  extra: 1"),
        _suite_text(
            cases="- name: c1\n  scenario: mini.yaml\n- name: c1\n  scenario: mini.yaml"
        ),
        _suite_text(cases="- name: c1\n  scenario: mini.yaml\n  baseline: ''"),
        _suite_text(cases="- name: c1\n  scenario: mini.yaml\n  baseline: true"),
        _suite_text() + "unknown_top: 1\n",
        "name: no-engines\ncases:\n  - name: c1\n    scenario: mini.yaml\n",
        "name: no-cases\nengines: [python]\n",
    ],
)
def test_load_suite_rejects_invalid_configs(tmp_path: Path, content: str) -> None:
    suite_path = tmp_path / "bad.yaml"
    suite_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        suite.load_suite(suite_path)


# --------------------------------------------------------------------------- median aggregation


def test_aggregate_median_report_math_errors_and_none_buckets() -> None:
    with pytest.raises(ValueError):
        suite.aggregate_median_report([])

    r1 = _report(
        scenario="median-case",
        target_url="http://median",
        total_requests=3,
        completed_requests=2,
        failed_requests=1,
        error_rate=0.3,
        duration_s=1.0,
        rps=2.0,
        output_tokens_per_sec=10.0,
        ttft_p95=10.0,
        itl_p95=2.0,
        e2e_p95=100.0,
        errors={"http_429": 1, "timeout": 2},
    )
    r2 = _report(
        scenario="other",
        target_url="http://other",
        total_requests=4,
        completed_requests=4,
        failed_requests=0,
        error_rate=0.0,
        duration_s=3.0,
        rps=4.0,
        output_tokens_per_sec=30.0,
        ttft_p95=30.0,
        itl_p95=6.0,
        e2e_p95=300.0,
        errors={"http_429": 3, "timeout": 4},
    )
    r3 = _report(
        total_requests=5,
        completed_requests=4,
        failed_requests=1,
        error_rate=0.2,
        duration_s=2.0,
        rps=6.0,
        output_tokens_per_sec=20.0,
        ttft_p95=20.0,
        itl_p95=4.0,
        e2e_p95=200.0,
        errors={"http_429": 2, "timeout": 0, "ignored_error": 2},
    )

    median = suite.aggregate_median_report([r1, r2, r3])

    assert median.scenario == "median-case"
    assert median.target_url == "http://median"
    assert median.total_requests == 4
    assert median.completed_requests == 4
    assert median.failed_requests == 1
    assert median.error_rate == pytest.approx(0.2)
    assert median.duration_s == pytest.approx(2.0)
    assert median.rps == pytest.approx(4.0)
    assert median.output_tokens_per_sec == pytest.approx(20.0)
    assert median.ttft_ms is not None and median.ttft_ms.p95 == pytest.approx(20.0)
    assert median.ttft_ms.p50 == pytest.approx(17.0)
    assert median.itl_ms is not None and median.itl_ms.p95 == pytest.approx(4.0)
    assert median.e2e_ms is not None and median.e2e_ms.p95 == pytest.approx(200.0)
    assert median.errors == {"http_429": 2, "timeout": 2}
    assert list(median.errors) == ["http_429", "timeout"]

    for bucket, kwargs in (
        ("ttft_ms", {"ttft_p95": None}),
        ("itl_ms", {"itl_p95": None}),
        ("e2e_ms", {"e2e_p95": None}),
    ):
        result = suite.aggregate_median_report([_report(), _report(**kwargs), _report()])
        assert getattr(result, bucket) is None


def test_aggregate_median_rounds_integer_fields_half_up() -> None:
    first = _report(
        total_requests=2,
        completed_requests=1,
        failed_requests=1,
        error_rate=0.5,
        errors={"http_429": 1},
    )
    second = _report(
        total_requests=3,
        completed_requests=2,
        failed_requests=1,
        error_rate=0.5,
        errors={"http_429": 2},
    )

    median = suite.aggregate_median_report([first, second])

    assert median.total_requests == 3
    assert median.completed_requests == 2
    assert median.failed_requests == 1
    assert median.ttft_ms is not None and median.ttft_ms.count == 4
    assert median.errors == {"http_429": 2}


# --------------------------------------------------------------------------- run_suite


def test_run_suite_matrix_order_warmup_median_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    out_dir = tmp_path / "artifacts"
    config = SuiteConfig(
        name="matrix-suite",
        target="http://127.0.0.1:9999",
        engines=("python", "cpp"),
        cases=(
            SuiteCaseConfig(name="c1", scenario=str(scenario)),
            SuiteCaseConfig(name="c2", scenario=str(scenario)),
        ),
        rounds=3,
        warmup_rounds=1,
        rules=CompareRules(max_error_rate=1.0),
    )
    calls: list[tuple[str, str, str, str | None]] = []
    secret = "sk-suite-unit-secret"

    monkeypatch.setattr(
        suite,
        "resolve_engine",
        lambda name, *, mode: EngineInfo(name=name, available=True),
    )

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        output = Path(out_path)
        round_number = int(output.stem.rsplit("_", 1)[1])
        calls.append((output.name, engine.name, target_url, api_key))
        ttft = {1: 1.0, 2: 10.0, 3: 30.0}[round_number]
        report = _report(
            scenario=Path(scenario_path).stem,
            target_url=target_url,
            ttft_p95=ttft,
            itl_p95=ttft / 5.0,
            output_tokens_per_sec=ttft * 10.0,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    report = suite.run_suite(config, out_dir=out_dir, api_key=secret)

    expected_names = [
        f"{case}__{engine}__round_{round_number}.json"
        for case in ("c1", "c2")
        for engine in ("python", "cpp")
        for round_number in (1, 2, 3)
    ]
    assert [call[0] for call in calls] == expected_names
    assert all(call[2] == "http://127.0.0.1:9999" for call in calls)
    assert all(call[3] == secret for call in calls)
    assert report.passed is True
    assert report.target_url == "http://127.0.0.1:9999"
    assert report.engines == ["python", "cpp"]
    assert len(report.results) == 4

    for cell in report.results:
        assert cell.passed is True
        assert cell.rounds_total == 3
        assert cell.rounds_measured == 2
        assert cell.compare is None
        assert cell.median_report is not None
        assert cell.median_report.ttft_ms is not None
        assert cell.median_report.ttft_ms.p95 == pytest.approx(20.0)
        assert cell.median_report.output_tokens_per_sec == pytest.approx(200.0)
        assert len(cell.report_paths) == 3
        assert all(Path(path).is_file() for path in cell.report_paths)

    summary_path = out_dir / "summary.json"
    markdown_path = out_dir / "report.md"
    assert summary_path.is_file()
    assert markdown_path.is_file()
    parsed = SuiteReport.from_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    assert parsed == report
    assert "matrix-suite" in markdown_path.read_text(encoding="utf-8")


def test_run_suite_target_override_and_baseline_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    baseline = _write_report(
        tmp_path / "baseline.json",
        _report(ttft_p95=50.0, itl_p95=10.0, output_tokens_per_sec=300.0),
    )
    out_dir = tmp_path / "out"
    config = SuiteConfig(
        name="regression-suite",
        target="http://from-config",
        engines=("python",),
        cases=(
            SuiteCaseConfig(
                name="c1",
                scenario=str(scenario),
                baseline=str(baseline),
            ),
        ),
        rounds=1,
        rules=CompareRules(max_ttft_p95_pct=5.0),
    )
    seen_targets: list[str] = []

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        seen_targets.append(target_url)
        report = _report(ttft_p95=100.0, itl_p95=10.0, output_tokens_per_sec=300.0)
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    report = suite.run_suite(
        config,
        out_dir=out_dir,
        target_url="http://from-cli",
    )

    cell = report.results[0]
    assert report.passed is False
    assert seen_targets == ["http://from-cli"]
    assert cell.compare is not None
    assert cell.compare.passed is False
    assert cell.failures
    assert any("TTFT P95" in failure for failure in cell.failures)
    assert "**Status:** FAIL" in (out_dir / "report.md").read_text(encoding="utf-8")
    parsed = SuiteReport.from_dict(
        json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    )
    assert parsed.passed is False


@pytest.mark.parametrize(("error_rate", "expected_pass"), [(0.05, True), (0.051, False)])
def test_run_suite_without_baseline_gates_error_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_rate: float,
    expected_pass: bool,
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    out_dir = tmp_path / f"out-{error_rate}"
    config = SuiteConfig(
        name="no-baseline",
        target="http://target",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario)),),
        rounds=1,
        rules=CompareRules(max_error_rate=0.05),
    )
    report_value = _report(
        total_requests=100,
        failed_requests=round(error_rate * 100),
        completed_requests=100 - round(error_rate * 100),
        error_rate=error_rate,
    )

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        Path(out_path).write_text(json.dumps(report_value.to_dict()), encoding="utf-8")
        return report_value

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    report = suite.run_suite(config, out_dir=out_dir)

    cell = report.results[0]
    assert cell.passed is expected_pass
    assert report.passed is expected_pass
    assert cell.compare is None
    if expected_pass:
        assert cell.failures == []
    else:
        assert any("error_rate" in failure for failure in cell.failures)


def test_run_suite_failure_isolation_redaction_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    secret = "sk-v4-unit-secret-123"
    out_dir = tmp_path / "failed-suite"
    config = SuiteConfig(
        name="failure-isolation",
        target="http://target",
        engines=("python", "cpp"),
        cases=(
            SuiteCaseConfig(name="c1", scenario=str(scenario)),
            SuiteCaseConfig(name="c2", scenario=str(scenario)),
        ),
        rounds=2,
    )
    calls: list[str] = []
    good_report = _report()
    monkeypatch.setattr(
        suite,
        "resolve_engine",
        lambda name, *, mode: EngineInfo(name=name, available=True),
    )

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        output = Path(out_path)
        calls.append(output.name)
        if engine.name == "python":
            raise EngineExecutionError(f"auth rejected for {secret}")
        if output.name.startswith("c1__cpp__round_1"):
            raise RuntimeError(f"temporary failure with {secret}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(good_report.to_dict()), encoding="utf-8")
        return good_report

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    report = suite.run_suite(config, out_dir=out_dir, api_key=secret)

    assert len(calls) == 8
    assert report.passed is False
    assert [cell.passed for cell in report.results] == [False, False, False, True]
    c1_python, c1_cpp, c2_python, c2_cpp = report.results
    assert c1_python.median_report is None
    assert c1_python.compare is None
    assert c1_python.report_paths == []
    assert len(c1_python.failures) == 2
    assert c1_cpp.median_report is None
    assert len(c1_cpp.report_paths) == 1
    assert len(c1_cpp.failures) == 1
    assert c2_python.median_report is None
    assert c2_cpp.passed is True
    assert c2_cpp.median_report is not None
    assert len(c2_cpp.report_paths) == 2
    assert all(secret not in failure for cell in report.results for failure in cell.failures)

    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    markdown_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert secret not in summary_text
    assert secret not in markdown_text
    assert "FAIL" in markdown_text
    assert "auth rejected for ***" in markdown_text


def test_run_suite_preflight_failures_happen_before_any_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    out_dir = tmp_path / "out"
    calls = 0

    def fake_run(*args: Any, **kwargs: Any) -> BenchmarkReport:
        nonlocal calls
        calls += 1
        return _report()

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    no_target = SuiteConfig(
        name="no-target",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario)),),
    )
    with pytest.raises(ValueError, match="target URL is required"):
        suite.run_suite(no_target, out_dir=out_dir)

    missing_scenario = SuiteConfig(
        name="bad-scenario",
        target="http://target",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(tmp_path / "missing.yaml")),),
    )
    with pytest.raises(FileNotFoundError):
        suite.run_suite(missing_scenario, out_dir=out_dir)

    missing_baseline = SuiteConfig(
        name="bad-baseline",
        target="http://target",
        engines=("python",),
        cases=(
            SuiteCaseConfig(
                name="c1",
                scenario=str(scenario),
                baseline=str(tmp_path / "missing.json"),
            ),
        ),
    )
    with pytest.raises(FileNotFoundError):
        suite.run_suite(missing_baseline, out_dir=out_dir)

    malformed_baseline = tmp_path / "malformed.json"
    malformed_baseline.write_text("{not json", encoding="utf-8")
    bad_baseline_config = SuiteConfig(
        name="malformed-baseline",
        target="http://target",
        engines=("python",),
        cases=(
            SuiteCaseConfig(
                name="c1",
                scenario=str(scenario),
                baseline=str(malformed_baseline),
            ),
        ),
    )
    with pytest.raises(ValueError):
        suite.run_suite(bad_baseline_config, out_dir=out_dir)

    invalid_shape = tmp_path / "shape.json"
    invalid_shape.write_text(json.dumps({"scenario": "missing-fields"}), encoding="utf-8")
    invalid_shape_config = SuiteConfig(
        name="invalid-baseline-shape",
        target="http://target",
        engines=("python",),
        cases=(
            SuiteCaseConfig(
                name="c1",
                scenario=str(scenario),
                baseline=str(invalid_shape),
            ),
        ),
    )
    with pytest.raises(ValueError):
        suite.run_suite(invalid_shape_config, out_dir=out_dir)

    def unavailable(name: str, *, mode: str) -> EngineInfo:
        raise EngineUnavailableError(f"engine {name!r} is unavailable")

    monkeypatch.setattr(suite, "resolve_engine", unavailable)
    missing_engine = SuiteConfig(
        name="missing-engine",
        target="http://target",
        engines=("cpp",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario)),),
    )
    with pytest.raises(EngineUnavailableError):
        suite.run_suite(missing_engine, out_dir=out_dir)

    monkeypatch.setattr(
        suite,
        "resolve_engine",
        lambda name, *, mode: EngineInfo(name=name, available=True),
    )
    blocking_file = tmp_path / "not-a-dir"
    blocking_file.write_text("x", encoding="utf-8")
    valid = SuiteConfig(
        name="blocked-out",
        target="http://target",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario)),),
    )
    with pytest.raises(OSError):
        suite.run_suite(valid, out_dir=blocking_file)

    assert calls == 0


def test_run_suite_rejects_manually_constructed_invalid_config(tmp_path: Path) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    base = dict(
        name="invalid",
        target="http://target",
        engines=("python",),
        cases=(SuiteCaseConfig(name="c1", scenario=str(scenario)),),
    )
    with pytest.raises(ValueError):
        suite.run_suite(SuiteConfig(**base, rounds=0), out_dir=tmp_path / "a")
    with pytest.raises(ValueError):
        suite.run_suite(SuiteConfig(**base, rounds=2, warmup_rounds=2), out_dir=tmp_path / "b")
    with pytest.raises(ValueError):
        suite.run_suite(SuiteConfig(**{**base, "engines": ()}), out_dir=tmp_path / "c")
    with pytest.raises(ValueError):
        suite.run_suite(SuiteConfig(**{**base, "cases": ()}), out_dir=tmp_path / "d")
    with pytest.raises(ValueError):
        suite.run_suite(
            SuiteConfig(
                **{**base, "rules": CompareRules(max_ttft_p95_pct=float("nan"))},
            ),
            out_dir=tmp_path / "e",
        )


# --------------------------------------------------------------------------- Markdown


def test_render_suite_markdown_contains_status_metrics_and_failures() -> None:
    passed_cell = SuiteCaseResult(
        case="alpha",
        engine="python",
        passed=True,
        rounds_total=3,
        rounds_measured=2,
        median_report=_report(
            ttft_p95=123.45,
            itl_p95=12.34,
            output_tokens_per_sec=456.78,
            rps=7.89,
            error_rate=0.0,
        ),
        compare=CompareResult(passed=True),
        report_paths=[],
    )
    failed_cell = SuiteCaseResult(
        case="bad|case",
        engine="rust",
        passed=False,
        rounds_total=1,
        rounds_measured=1,
        median_report=_report(error_rate=0.25),
        compare=None,
        failures=["error_rate regression: candidate 0.2500 > limit 0.0100", "line one\nline two"],
        report_paths=[],
    )
    report = SuiteReport(
        name="weekly-suite",
        target_url="http://127.0.0.1:8080",
        engines=["python", "rust"],
        rounds=3,
        warmup_rounds=1,
        passed=False,
        results=[passed_cell, failed_cell],
    )

    markdown = suite.render_suite_markdown(report)

    assert "# Suite: weekly-suite" in markdown
    assert "**Status:** FAIL" in markdown
    header = "| Case | Engine | Status | TTFT P95 (ms) | ITL P95 (ms) | tok/s | rps | error_rate |"
    assert header in markdown
    assert "| alpha | python | PASS | 123.45 | 12.34 | 456.78 | 7.89 | 0.0000 |" in markdown
    assert "bad\\|case" in markdown
    assert "error_rate regression: candidate 0.2500 > limit 0.0100" in markdown
    assert "line one\n  line two" in markdown
    assert markdown.endswith("\n")

    report.passed = True
    report.results = [passed_cell]
    passing_markdown = suite.render_suite_markdown(report)
    assert "**Status:** PASS" in passing_markdown


def test_render_suite_markdown_handles_missing_median_report() -> None:
    report = SuiteReport(
        name="empty-metrics",
        target_url="http://target",
        engines=["python"],
        rounds=1,
        warmup_rounds=0,
        passed=False,
        results=[
            SuiteCaseResult(
                case="c1",
                engine="python",
                passed=False,
                rounds_total=1,
                rounds_measured=1,
                failures=["engine failed"],
            )
        ],
    )

    markdown = suite.render_suite_markdown(report)

    assert "| c1 | python | FAIL | - | - | - | - | - |" in markdown
    assert "- engine failed" in markdown


# --------------------------------------------------------------------------- CLI


def test_suite_parser_accepts_required_and_optional_arguments() -> None:
    args = cli.build_parser().parse_args(
        ["suite", "--config", "suite.yaml", "--out-dir", "out"]
    )

    assert args.command == "suite"
    assert args.config == "suite.yaml"
    assert args.out_dir == "out"
    assert args.target is None
    assert args.api_key is None


def test_cli_suite_passes_and_writes_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario = _write_scenario(tmp_path / "mini.yaml")
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        _suite_text(name="cli-pass", rounds="1", target="http://from-yaml"),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    seen_targets: list[str] = []

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        seen_targets.append(target_url)
        report = _report()
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(suite, "run_with_engine", fake_run)

    code = cli.main(["suite", "--config", str(suite_path), "--out-dir", str(out_dir)])

    captured = capsys.readouterr()
    assert code == 0
    assert seen_targets == ["http://from-yaml"]
    assert "**Status:** PASS" in captured.out
    assert "summary written to:" in captured.out
    assert "report written to:" in captured.out
    assert captured.err == ""
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert scenario.is_file()


def test_cli_suite_returns_2_and_redacts_engine_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_scenario(tmp_path / "mini.yaml")
    secret = "sk-cli-suite-secret-456"
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(_suite_text(rounds="1"), encoding="utf-8")
    out_dir = tmp_path / "out"

    def fake_fail(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        raise EngineExecutionError(f"rejected key {secret}")

    monkeypatch.setattr(suite, "run_with_engine", fake_fail)

    code = cli.main(
        [
            "suite",
            "--config",
            str(suite_path),
            "--target",
            "http://target",
            "--out-dir",
            str(out_dir),
            "--api-key",
            secret,
        ]
    )

    captured = capsys.readouterr()
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    markdown_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert code == 2
    assert secret not in captured.out
    assert secret not in captured.err
    assert secret not in summary_text
    assert secret not in markdown_text
    assert "rejected key ***" in captured.out
    assert "**Status:** FAIL" in captured.out


def test_cli_suite_maps_config_and_io_errors_to_single_line_exit_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_scenario(tmp_path / "mini.yaml")
    missing_path = tmp_path / "missing.yaml"

    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(missing_path),
                "--out-dir",
                str(tmp_path / "out1"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(_suite_text() + "unknown: 1\n", encoding="utf-8")
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(invalid_path),
                "--out-dir",
                str(tmp_path / "out2"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err

    no_target_path = tmp_path / "no_target.yaml"
    no_target_path.write_text(_suite_text(), encoding="utf-8")
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(no_target_path),
                "--out-dir",
                str(tmp_path / "out3"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "target" in err
    assert "Traceback" not in err

    def unavailable(name: str, *, mode: str) -> EngineInfo:
        raise EngineUnavailableError(
            f"engine {name!r} is unavailable; build it with: make -C engines/cpp"
        )

    monkeypatch.setattr(suite, "resolve_engine", unavailable)
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(no_target_path),
                "--target",
                "http://target",
                "--out-dir",
                str(tmp_path / "out4"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "make -C engines/cpp" in err
    assert "Traceback" not in err

    monkeypatch.setattr(
        suite,
        "resolve_engine",
        lambda name, *, mode: EngineInfo(name=name, available=True),
    )
    blocking_file = tmp_path / "blocking-file"
    blocking_file.write_text("x", encoding="utf-8")
    assert (
        cli.main(
            [
                "suite",
                "--config",
                str(no_target_path),
                "--target",
                "http://target",
                "--out-dir",
                str(blocking_file),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err

    assert cli.main(["suite", "--config", str(no_target_path)]) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
