"""Unit tests for V5: concurrency ladder sweep and SLO capacity knee finder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from infer_bench import cli, sweep
from infer_bench.engines import EngineExecutionError, EngineInfo, EngineUnavailableError
from infer_bench.schemas import (
    BenchmarkReport,
    LatencyStats,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
)
from infer_bench.sweep import (
    evaluate_step_slo,
    parse_concurrencies,
    render_sweep_markdown,
    run_sweep,
)

pytestmark = pytest.mark.v5_sweep

SECRET = "sk-v5-unit-secret-555"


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


def _make_report(
    *,
    scenario: str = "v5-unit",
    ttft_p95: float | None = 40.0,
    itl_p95: float | None = 8.0,
    e2e_p95: float | None = 100.0,
    error_rate: float = 0.0,
    tok_s: float = 100.0,
    rps: float = 12.0,
    target_url: str = "http://127.0.0.1:8080",
) -> BenchmarkReport:
    return BenchmarkReport(
        scenario=scenario,
        target_url=target_url,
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
        errors={},
    )


def _write_scenario(path: Path, *, name: str = "v5-unit") -> str:
    content = "\n".join(
        [
            f"name: {name}",
            "model: mock-llm",
            "num_requests: 6",
            "max_concurrency: 1",
            "arrival_rate_rps: 20.0",
            "prompt_chars: 96",
            "shared_prefix_ratio: 0.5",
            "max_tokens: 3",
            "timeout_s: 5.0",
            "seed: 7",
            "warmup_requests: 1",
            "include_usage: true",
            "extra_headers:",
            "  X-Tenant-Id: sweep-unit",
        ]
    )
    path.write_text(content + "\n", encoding="utf-8")
    return content + "\n"


def _concurrency_from_scenario(scenario_path: str | Path) -> int:
    raw = yaml.safe_load(Path(scenario_path).read_text(encoding="utf-8"))
    return int(raw["max_concurrency"])


# --------------------------------------------------------------------------- parse_concurrencies


def test_parse_concurrencies_sorts_strips_and_deduplicates() -> None:
    assert parse_concurrencies("8, 2, 4") == [2, 4, 8]
    assert parse_concurrencies("1") == [1]
    assert parse_concurrencies(" 3 , 1 , 2 ") == [1, 2, 3]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        ",",
        "1,",
        ",2",
        "1,,2",
        "0",
        "00",
        "-1",
        "+1",
        "1.5",
        "1,2.5",
        "abc",
        "1,abc",
        "1 2",
        "1_0",
        "1,1",
        "2, 02",
        "²",
    ],
)
def test_parse_concurrencies_rejects_invalid_input(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_concurrencies(raw)


# --------------------------------------------------------------------------- evaluate_step_slo


def test_evaluate_step_slo_inclusive_bounds_and_unset_limits() -> None:
    rules = SweepSloRules(
        max_ttft_p95_ms=40.0,
        max_itl_p95_ms=8.0,
        max_e2e_p95_ms=100.0,
        max_error_rate=0.05,
    )
    assert evaluate_step_slo(_make_report(error_rate=0.05), rules) == []

    unset_rules = SweepSloRules(max_error_rate=0.0)
    report = _make_report(ttft_p95=None, itl_p95=None, e2e_p95=None, error_rate=0.0)
    assert evaluate_step_slo(report, unset_rules) == []


@pytest.mark.parametrize(
    ("report_kwargs", "rules", "expected_fragment"),
    [
        ({"error_rate": 0.02}, SweepSloRules(max_error_rate=0.01), "error_rate"),
        ({"ttft_p95": 51.0}, SweepSloRules(max_ttft_p95_ms=50.0), "ttft_ms.p95"),
        ({"itl_p95": 11.0}, SweepSloRules(max_itl_p95_ms=10.0), "itl_ms.p95"),
        ({"e2e_p95": 121.0}, SweepSloRules(max_e2e_p95_ms=120.0), "e2e_ms.p95"),
    ],
)
def test_evaluate_step_slo_detects_each_limit(
    report_kwargs: dict[str, Any],
    rules: SweepSloRules,
    expected_fragment: str,
) -> None:
    failures = evaluate_step_slo(_make_report(**report_kwargs), rules)
    assert len(failures) == 1
    assert expected_fragment in failures[0]


def test_evaluate_step_slo_collects_all_violations() -> None:
    rules = SweepSloRules(
        max_ttft_p95_ms=40.0,
        max_itl_p95_ms=8.0,
        max_e2e_p95_ms=100.0,
        max_error_rate=0.01,
    )
    failures = evaluate_step_slo(
        _make_report(ttft_p95=80.0, itl_p95=20.0, e2e_p95=200.0, error_rate=0.2),
        rules,
    )
    assert len(failures) == 4
    joined = "\n".join(failures)
    for fragment in ("error_rate", "ttft_ms.p95", "itl_ms.p95", "e2e_ms.p95"):
        assert fragment in joined


def test_evaluate_step_slo_fails_closed_when_configured_bucket_is_missing() -> None:
    rules = SweepSloRules(
        max_ttft_p95_ms=50.0,
        max_itl_p95_ms=10.0,
        max_e2e_p95_ms=120.0,
    )
    failures = evaluate_step_slo(
        _make_report(ttft_p95=None, itl_p95=None, e2e_p95=None),
        rules,
    )
    assert len(failures) == 3
    assert all("fail-closed" in failure for failure in failures)


# --------------------------------------------------------------------------- run_sweep


def test_run_sweep_preserves_all_scenario_fields_and_runs_ascending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    original_text = _write_scenario(scenario_path, name="v5-preserve")
    original_mapping = yaml.safe_load(original_text)
    out_dir = tmp_path / "out"
    seen: list[tuple[int, Path, dict[str, Any], str, str | None]] = []
    throughput = {1: 90.0, 2: 150.0, 4: 120.0}

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        mapping = yaml.safe_load(Path(scenario_path).read_text(encoding="utf-8"))
        concurrency = int(mapping["max_concurrency"])
        seen.append((concurrency, Path(scenario_path), mapping, target_url, api_key))
        report = _make_report(scenario="v5-preserve", tok_s=throughput[concurrency])
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(sweep, "run_with_engine", fake_run)

    report = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[4, 1, 2],
        out_dir=out_dir,
        api_key="sk-preserve",
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
    )

    assert scenario_path.read_text(encoding="utf-8") == original_text
    assert report.max_safe_concurrency == 4
    assert report.peak_safe_tok_s == 150.0
    assert [item[0] for item in seen] == [1, 2, 4]
    for concurrency, temp_path, mapping, target_url, api_key in seen:
        assert mapping["max_concurrency"] == concurrency
        for key, value in original_mapping.items():
            if key != "max_concurrency":
                assert mapping[key] == value
        assert mapping["warmup_requests"] == 1
        assert mapping["include_usage"] is True
        assert mapping["extra_headers"] == {"X-Tenant-Id": "sweep-unit"}
        assert target_url == "http://127.0.0.1:9999"
        assert api_key == "sk-preserve"
        assert not temp_path.exists()

    for concurrency in (1, 2, 4):
        step_file = out_dir / "steps" / f"c{concurrency}.json"
        assert step_file.is_file()
        raw_step = BenchmarkReport.from_dict(json.loads(step_file.read_text(encoding="utf-8")))
        assert raw_step.output_tokens_per_sec == throughput[concurrency]

    summary_path = out_dir / "summary.json"
    markdown_path = out_dir / "report.md"
    assert summary_path.is_file()
    assert markdown_path.is_file()
    summary = SweepReport.from_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    assert summary.scenario == "v5-preserve"
    assert summary.engine == "python"
    assert summary.target_url == "http://127.0.0.1:9999"
    assert summary.concurrencies == [1, 2, 4]
    assert summary.stopped_early is False
    assert summary.max_safe_concurrency == 4
    assert summary.peak_safe_tok_s == 150.0
    assert [step.concurrency for step in summary.steps] == [1, 2, 4]
    assert all(step.passed for step in summary.steps)
    assert all(step.report_path is not None for step in summary.steps)
    assert "v5-preserve" in markdown_path.read_text(encoding="utf-8")


def test_run_sweep_capacity_metrics_use_only_passed_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    out_dir = tmp_path / "out"
    behavior = {
        1: _make_report(ttft_p95=20.0, tok_s=100.0),
        2: _make_report(ttft_p95=30.0, tok_s=150.0),
        4: _make_report(ttft_p95=90.0, tok_s=250.0),
        8: _make_report(ttft_p95=30.0, tok_s=120.0),
    }

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        report = behavior[_concurrency_from_scenario(scenario_path)]
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(sweep, "run_with_engine", fake_run)

    report = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[8, 4, 2, 1],
        out_dir=out_dir,
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
    )

    assert [step.concurrency for step in report.steps] == [1, 2, 4, 8]
    assert [step.passed for step in report.steps] == [True, True, False, True]
    assert report.max_safe_concurrency == 8
    # The failed c4 step's higher throughput must not count, and peak tok/s is
    # independent of which concurrency set max_safe_concurrency.
    assert report.peak_safe_tok_s == 150.0


def test_run_sweep_stop_on_violation_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    calls: list[int] = []

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        concurrency = _concurrency_from_scenario(scenario_path)
        calls.append(concurrency)
        report = _make_report(ttft_p95=80.0 if concurrency >= 2 else 20.0)
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(sweep, "run_with_engine", fake_run)
    rules = SweepSloRules(max_ttft_p95_ms=50.0)

    out_early = tmp_path / "out_early"
    report_early = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1, 2, 4],
        out_dir=out_early,
        rules=rules,
        stop_on_violation=True,
    )
    assert calls == [1, 2]
    assert [step.concurrency for step in report_early.steps] == [1, 2]
    assert report_early.stopped_early is True
    assert report_early.max_safe_concurrency == 1
    assert not (out_early / "steps" / "c4.json").exists()

    calls.clear()
    report_last = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1, 2],
        out_dir=tmp_path / "out_last",
        rules=rules,
        stop_on_violation=True,
    )
    assert calls == [1, 2]
    assert [step.concurrency for step in report_last.steps] == [1, 2]
    assert report_last.stopped_early is False
    assert report_last.max_safe_concurrency == 1

    calls.clear()
    report_all = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1, 2, 4],
        out_dir=tmp_path / "out_all",
        rules=rules,
        stop_on_violation=False,
    )
    assert calls == [1, 2, 4]
    assert [step.concurrency for step in report_all.steps] == [1, 2, 4]
    assert report_all.stopped_early is False
    assert report_all.max_safe_concurrency == 1


def test_run_sweep_captures_step_exception_and_redacts_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    out_dir = tmp_path / "out"

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        concurrency = _concurrency_from_scenario(scenario_path)
        if concurrency == 2:
            raise EngineExecutionError(f"rejected token {SECRET}\nsecond detail line")
        report = _make_report(tok_s=50.0)
        Path(out_path).write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report

    monkeypatch.setattr(sweep, "run_with_engine", fake_run)

    report = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1, 2],
        out_dir=out_dir,
        api_key=SECRET,
        rules=SweepSloRules(),
    )

    assert report.max_safe_concurrency == 1
    assert report.steps[0].passed is True
    failed = report.steps[1]
    assert failed.concurrency == 2
    assert failed.passed is False
    assert failed.report is None
    assert failed.report_path is None
    assert failed.failures
    assert SECRET not in failed.failures[0]
    assert "***" in failed.failures[0]
    assert "concurrency 2 failed" in failed.failures[0]
    assert "second detail line" in failed.failures[0]
    assert not (out_dir / "steps" / "c2.json").exists()

    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    markdown_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert SECRET not in summary_text
    assert SECRET not in markdown_text
    assert "***" in summary_text
    assert "***" in markdown_text


def test_run_sweep_rejects_non_report_engine_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> Any:
        return {"not": "a report"}

    monkeypatch.setattr(sweep, "run_with_engine", fake_run)

    report = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1],
        out_dir=tmp_path / "out",
    )

    assert report.max_safe_concurrency is None
    assert report.peak_safe_tok_s == 0.0
    assert report.steps[0].passed is False
    assert report.steps[0].report is None
    assert "invalid report type" in report.steps[0].failures[0]
    assert report.rules == SweepSloRules()


def test_run_sweep_uses_resolved_engine_for_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    captured: dict[str, Any] = {}

    def fake_resolve(
        choice: str,
        *,
        mode: str = "run",
        engine_bin: str | Path | None = None,
    ) -> EngineInfo:
        captured.update(choice=choice, mode=mode, engine_bin=engine_bin)
        return EngineInfo(name="rust", available=True, executable="/bin/rust", modes=("run",))

    def fake_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        return _make_report()

    monkeypatch.setattr(sweep, "resolve_engine", fake_resolve)
    monkeypatch.setattr(sweep, "run_with_engine", fake_run)

    report = run_sweep(
        scenario_path,
        target_url="http://127.0.0.1:9999",
        concurrencies=[1],
        out_dir=tmp_path / "out",
        engine="rust",
        engine_bin="/tmp/fake-rust-bin",
    )

    assert captured == {
        "choice": "rust",
        "mode": "run",
        "engine_bin": "/tmp/fake-rust-bin",
    }
    assert report.engine == "rust"


def test_run_sweep_rejects_unavailable_resolved_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)

    def fake_resolve(
        choice: str,
        *,
        mode: str = "run",
        engine_bin: str | Path | None = None,
    ) -> EngineInfo:
        return EngineInfo(
            name="cpp",
            available=False,
            executable=None,
            modes=("run",),
            build_hint="make -C engines/cpp",
        )

    monkeypatch.setattr(sweep, "resolve_engine", fake_resolve)

    with pytest.raises(EngineUnavailableError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out",
            engine="cpp",
        )


@pytest.mark.parametrize(
    "bad_concurrencies",
    [
        [],
        [0],
        [-1],
        [1, 1],
        [1, 2.5],
        [True],
        ["2"],
        "1,2",
    ],
)
def test_run_sweep_rejects_invalid_concurrencies_before_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_concurrencies: Any,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    calls: list[int] = []
    monkeypatch.setattr(sweep, "run_with_engine", lambda *args, **kwargs: calls.append(1))

    with pytest.raises(ValueError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=bad_concurrencies,
            out_dir=tmp_path / "out",
        )
    assert calls == []


@pytest.mark.parametrize(
    "bad_rules",
    [
        SweepSloRules(max_ttft_p95_ms=-0.1),
        SweepSloRules(max_ttft_p95_ms=math.inf),
        SweepSloRules(max_ttft_p95_ms=math.nan),
        SweepSloRules(max_ttft_p95_ms=True),
        SweepSloRules(max_itl_p95_ms=-1.0),
        SweepSloRules(max_e2e_p95_ms=math.inf),
        SweepSloRules(max_error_rate=-0.01),
        SweepSloRules(max_error_rate=math.inf),
        SweepSloRules(max_error_rate=math.nan),
    ],
)
def test_run_sweep_rejects_invalid_rules_before_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_rules: SweepSloRules,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    calls: list[int] = []
    monkeypatch.setattr(sweep, "run_with_engine", lambda *args, **kwargs: calls.append(1))

    with pytest.raises(ValueError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out",
            rules=bad_rules,
        )
    assert calls == []


def test_run_sweep_preflight_rejects_bad_target_and_out_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    calls: list[int] = []
    monkeypatch.setattr(sweep, "run_with_engine", lambda *args, **kwargs: calls.append(1))

    for target in ("", "   "):
        with pytest.raises(ValueError):
            run_sweep(
                scenario_path,
                target_url=target,
                concurrencies=[1],
                out_dir=tmp_path / "out",
            )

    for bad_out in ("", "   "):
        with pytest.raises(ValueError):
            run_sweep(
                scenario_path,
                target_url="http://127.0.0.1:9999",
                concurrencies=[1],
                out_dir=bad_out,
            )

    out_as_file = tmp_path / "out-as-file"
    out_as_file.write_text("occupied", encoding="utf-8")
    with pytest.raises(OSError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=out_as_file,
        )

    out_with_file_steps = tmp_path / "out-with-file-steps"
    out_with_file_steps.mkdir()
    (out_with_file_steps / "steps").write_text("occupied", encoding="utf-8")
    with pytest.raises(OSError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=out_with_file_steps,
        )

    assert calls == []


def test_run_sweep_preflight_rejects_missing_scenario_and_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    _write_scenario(scenario_path)
    calls: list[int] = []
    monkeypatch.setattr(sweep, "run_with_engine", lambda *args, **kwargs: calls.append(1))

    with pytest.raises(FileNotFoundError):
        run_sweep(
            tmp_path / "missing.yaml",
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out-missing",
        )

    bad_scenario = tmp_path / "bad.yaml"
    bad_scenario.write_text("name: bad\nunknown_field: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_sweep(
            bad_scenario,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out-bad",
        )

    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("name: [unterminated\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        run_sweep(
            broken_yaml,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out-broken",
        )

    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))
    with pytest.raises(EngineUnavailableError) as exc_info:
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out-missing-cpp",
            engine="cpp",
        )
    assert "make -C engines/cpp" in str(exc_info.value)

    with pytest.raises(ValueError):
        run_sweep(
            scenario_path,
            target_url="http://127.0.0.1:9999",
            concurrencies=[1],
            out_dir=tmp_path / "out-bad-bin",
            engine="python",
            engine_bin="/bin/true",
        )

    assert calls == []


# --------------------------------------------------------------------------- render_sweep_markdown


def test_render_sweep_markdown_contains_metrics_and_escapes_table_cells() -> None:
    passed_step = SweepStepResult(
        concurrency=1,
        passed=True,
        report=_make_report(
            scenario="sweep-unit",
            ttft_p95=40.0,
            itl_p95=8.0,
            e2e_p95=100.0,
            tok_s=123.456,
            rps=12.345,
        ),
        failures=[],
        report_path="steps/c1.json",
    )
    failed_step = SweepStepResult(
        concurrency=2,
        passed=False,
        report=None,
        failures=["engine failed | pipe\nnext line"],
        report_path=None,
    )
    report = SweepReport(
        scenario="sweep-unit",
        engine="rust",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 2],
        rules=SweepSloRules(max_ttft_p95_ms=50.0, max_error_rate=0.01),
        stopped_early=True,
        max_safe_concurrency=1,
        peak_safe_tok_s=123.456,
        steps=[passed_step, failed_step],
    )

    markdown = render_sweep_markdown(report)

    assert "# Sweep: sweep-unit" in markdown
    assert "- Scenario: sweep-unit" in markdown
    assert "- Engine: rust" in markdown
    assert "- Target: http://127.0.0.1:8080" in markdown
    assert "- max_safe_concurrency: 1" in markdown
    assert "- peak_safe_tok_s: 123.46" in markdown
    assert "- stopped_early: true" in markdown
    assert "| Concurrency | Status | TTFT P95 (ms) | ITL P95 (ms) | E2E P95 (ms) |" in markdown
    assert "tok/s" in markdown
    assert "rps" in markdown
    assert "error_rate" in markdown
    assert "| 1 | PASS | 40.00 | 8.00 | 100.00 | 123.46 | 12.35 | 0.0000 | - |" in markdown
    assert (
        "| 2 | FAIL | - | - | - | - | - | - | engine failed \\| pipe next line |"
        in markdown
    )
    assert "- engine failed | pipe\n  next line" in markdown


def test_render_sweep_markdown_handles_no_safe_concurrency() -> None:
    report = SweepReport(
        scenario="no-safe",
        engine="python",
        target_url="http://127.0.0.1:8080",
        concurrencies=[1, 2],
        rules=SweepSloRules(),
        stopped_early=False,
        max_safe_concurrency=None,
        peak_safe_tok_s=0.0,
        steps=[],
    )

    markdown = render_sweep_markdown(report)

    assert "- max_safe_concurrency: none" in markdown
    assert "- peak_safe_tok_s: 0.00" in markdown
    assert "- stopped_early: false" in markdown
    assert "None." in markdown


# --------------------------------------------------------------------------- CLI


def test_cli_sweep_parser_defaults_and_overrides() -> None:
    parser = cli.build_parser()
    defaults = parser.parse_args(
        [
            "sweep",
            "--scenario",
            "s.yaml",
            "--target",
            "http://127.0.0.1:8080",
            "--concurrencies",
            "8,2,4",
            "--out-dir",
            "out",
        ]
    )
    assert defaults.command == "sweep"
    assert defaults.scenario == "s.yaml"
    assert defaults.target == "http://127.0.0.1:8080"
    assert defaults.concurrencies == "8,2,4"
    assert defaults.out_dir == "out"
    assert defaults.engine == "python"
    assert defaults.engine_bin is None
    assert defaults.api_key is None
    assert defaults.max_ttft_p95_ms is None
    assert defaults.max_itl_p95_ms is None
    assert defaults.max_e2e_p95_ms is None
    assert defaults.max_error_rate == 0.01
    assert defaults.stop_on_violation is False

    overrides = parser.parse_args(
        [
            "sweep",
            "--scenario",
            "s.yaml",
            "--target",
            "http://127.0.0.1:8080",
            "--concurrencies",
            "1,2",
            "--out-dir",
            "out",
            "--engine",
            "rust",
            "--engine-bin",
            "/bin/rust",
            "--api-key",
            "k",
            "--max-ttft-p95-ms",
            "50",
            "--max-itl-p95-ms",
            "10",
            "--max-e2e-p95-ms",
            "200",
            "--max-error-rate",
            "0.02",
            "--stop-on-violation",
        ]
    )
    assert overrides.engine == "rust"
    assert overrides.engine_bin == "/bin/rust"
    assert overrides.api_key == "k"
    assert overrides.max_ttft_p95_ms == 50.0
    assert overrides.max_itl_p95_ms == 10.0
    assert overrides.max_e2e_p95_ms == 200.0
    assert overrides.max_error_rate == 0.02
    assert overrides.stop_on_violation is True


def test_cli_sweep_wires_arguments_into_run_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}
    safe_concurrency: int | None = 4

    def fake_run_sweep(
        scenario_path: str | Path,
        *,
        target_url: str,
        concurrencies: list[int],
        out_dir: str | Path,
        engine: str = "python",
        engine_bin: str | Path | None = None,
        api_key: str | None = None,
        rules: SweepSloRules | None = None,
        stop_on_violation: bool = False,
    ) -> SweepReport:
        captured.update(
            scenario_path=scenario_path,
            target_url=target_url,
            concurrencies=concurrencies,
            out_dir=out_dir,
            engine=engine,
            engine_bin=engine_bin,
            api_key=api_key,
            rules=rules,
            stop_on_violation=stop_on_violation,
        )
        assert rules is not None
        return SweepReport(
            scenario="wired",
            engine="rust",
            target_url=target_url,
            concurrencies=concurrencies,
            rules=rules,
            stopped_early=stop_on_violation,
            max_safe_concurrency=safe_concurrency,
            peak_safe_tok_s=88.0 if safe_concurrency is not None else 0.0,
            steps=[],
        )

    monkeypatch.setattr(cli, "run_sweep", fake_run_sweep)
    out_dir = tmp_path / "out"
    argv = [
        "sweep",
        "--scenario",
        "s.yaml",
        "--target",
        "http://127.0.0.1:8080",
        "--concurrencies",
        "8,2,4",
        "--out-dir",
        str(out_dir),
        "--engine",
        "rust",
        "--engine-bin",
        "/bin/rust",
        "--api-key",
        "k",
        "--max-ttft-p95-ms",
        "50",
        "--max-itl-p95-ms",
        "10",
        "--max-e2e-p95-ms",
        "200",
        "--max-error-rate",
        "0.02",
        "--stop-on-violation",
    ]

    assert cli.main(argv) == 0
    captured_out = capsys.readouterr()
    assert captured_out.err == ""
    assert "summary written to:" in captured_out.out
    assert "report written to:" in captured_out.out
    assert captured["scenario_path"] == "s.yaml"
    assert captured["target_url"] == "http://127.0.0.1:8080"
    assert captured["concurrencies"] == [2, 4, 8]
    assert captured["out_dir"] == str(out_dir)
    assert captured["engine"] == "rust"
    assert captured["engine_bin"] == "/bin/rust"
    assert captured["api_key"] == "k"
    assert captured["stop_on_violation"] is True
    rules = captured["rules"]
    assert isinstance(rules, SweepSloRules)
    assert rules.max_ttft_p95_ms == 50.0
    assert rules.max_itl_p95_ms == 10.0
    assert rules.max_e2e_p95_ms == 200.0
    assert rules.max_error_rate == 0.02

    safe_concurrency = None
    assert cli.main(argv) == 2
    captured_out = capsys.readouterr()
    assert "max_safe_concurrency: none" in captured_out.out
    assert captured_out.err == ""


def test_cli_sweep_usage_errors_return_1_without_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for argv in (
        ["sweep"],
        [
            "sweep",
            "--scenario",
            "s.yaml",
            "--target",
            "http://127.0.0.1:8080",
            "--concurrencies",
            "1",
        ],
        [
            "sweep",
            "--scenario",
            "s.yaml",
            "--target",
            "http://127.0.0.1:8080",
            "--concurrencies",
            "1",
            "--out-dir",
            "out",
            "--engine",
            "bogus",
        ],
    ):
        assert cli.main(argv) == 1
        captured = capsys.readouterr()
        assert "error" in captured.err
        assert "Traceback" not in captured.err
        assert len(captured.err.strip().splitlines()) == 1


def test_cli_usage_error_redacts_misplaced_api_key(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(
        [
            "--api-key",
            SECRET,
            "sweep",
            "--scenario",
            "s.yaml",
            "--target",
            "http://127.0.0.1:8080",
            "--concurrencies",
            "1",
            "--out-dir",
            "out",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert SECRET not in captured.err
    assert SECRET not in captured.out
    assert "Traceback" not in captured.err


def test_cli_sweep_config_and_engine_errors_return_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario = tmp_path / "scenario.yaml"
    _write_scenario(scenario)

    def must_not_run(*args: Any, **kwargs: Any) -> BenchmarkReport:
        raise AssertionError("engine must not run for preflight failures")

    monkeypatch.setattr(sweep, "run_with_engine", must_not_run)
    base = [
        "sweep",
        "--scenario",
        str(scenario),
        "--target",
        "http://127.0.0.1:1",
        "--out-dir",
        str(tmp_path / "out"),
    ]
    bad_cases = [
        [*base, "--concurrencies", "0,2"],
        [*base, "--concurrencies", "2,2"],
        [*base, "--concurrencies", "1", "--max-itl-p95-ms", "-1"],
        [*base, "--concurrencies", "1", "--max-e2e-p95-ms", "nan"],
        [*base, "--concurrencies", "1", "--max-error-rate", "inf"],
        [*base, "--concurrencies", "1", "--max-error-rate", "-0.1"],
        [*base, "--concurrencies", "1", "--engine-bin", "/bin/true"],
        [
            "sweep",
            "--scenario",
            str(tmp_path / "absent.yaml"),
            "--target",
            "http://127.0.0.1:1",
            "--concurrencies",
            "1",
            "--out-dir",
            str(tmp_path / "out-absent"),
        ],
    ]
    for argv in bad_cases:
        assert cli.main(argv) == 1
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert len(err.strip().splitlines()) == 1

    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))
    assert cli.main([*base, "--concurrencies", "1", "--engine", "cpp"]) == 1
    err = capsys.readouterr().err
    assert "make -C engines/cpp" in err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1

    out_as_file = tmp_path / "out-as-file"
    out_as_file.write_text("occupied", encoding="utf-8")
    assert (
        cli.main(
            [
                "sweep",
                "--scenario",
                str(scenario),
                "--target",
                "http://127.0.0.1:1",
                "--concurrencies",
                "1",
                "--out-dir",
                str(out_as_file),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_cli_sweep_redacts_api_key_from_outputs_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario = tmp_path / "scenario.yaml"
    _write_scenario(scenario)

    def failing_run(
        engine: EngineInfo,
        *,
        scenario_path: str | Path,
        target_url: str,
        out_path: str | Path,
        api_key: str | None = None,
    ) -> BenchmarkReport:
        raise EngineExecutionError(f"rejected token {SECRET}")

    monkeypatch.setattr(sweep, "run_with_engine", failing_run)
    out_dir = tmp_path / SECRET

    code = cli.main(
        [
            "sweep",
            "--scenario",
            str(scenario),
            "--target",
            "http://127.0.0.1:1",
            "--concurrencies",
            "1,2",
            "--out-dir",
            str(out_dir),
            "--api-key",
            SECRET,
        ]
    )

    captured = capsys.readouterr()
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    markdown_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert code == 2
    for blob in (captured.out, captured.err, summary_text, markdown_text):
        assert SECRET not in blob
    assert "***" in captured.out
    assert "***" in summary_text
    assert "***" in markdown_text
    assert str(out_dir) not in captured.out

    missing_scenario = tmp_path / f"{SECRET}.yaml"
    code = cli.main(
        [
            "sweep",
            "--scenario",
            str(missing_scenario),
            "--target",
            "http://127.0.0.1:1",
            "--concurrencies",
            "1",
            "--out-dir",
            str(tmp_path / "out-missing"),
            "--api-key",
            SECRET,
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert SECRET not in captured.err
    assert "Traceback" not in captured.err
