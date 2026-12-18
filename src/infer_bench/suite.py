"""Matrix benchmark suite runner and Markdown/JSON report generator (V4)."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from infer_bench._redaction import redact_text, redact_value
from infer_bench.compare import compare_reports
from infer_bench.engines import (
    RUN_ENGINES,
    EngineExecutionError,
    EngineInfo,
    EngineUnavailableError,
    resolve_engine,
    run_with_engine,
)
from infer_bench.scenario import load_scenario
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

_TOP_LEVEL_FIELDS = frozenset(
    {"name", "target", "engines", "rounds", "warmup_rounds", "rules", "cases"}
)
_CASE_FIELDS = frozenset({"name", "scenario", "baseline"})
_RULE_FIELDS = frozenset(item.name for item in fields(CompareRules))


def _reject_unknown_fields(data: dict[Any, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(str(key) for key in data if not isinstance(key, str) or key not in allowed)
    if unknown:
        raise ValueError(f"{context} has unknown field(s): {', '.join(unknown)}")


def _as_nonempty_str(context: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string, got {value!r}")
    return value


def _validate_case_name(context: str, value: Any) -> str:
    name = _as_nonempty_str(context, value)
    if (
        "/" in name
        or "\\" in name
        or "\x00" in name
        or "\r" in name
        or "\n" in name
        or name in (".", "..")
        or ".." in name
        or Path(name).name != name
    ):
        raise ValueError(f"{context} contains unsafe path characters: {name!r}")
    return name


def _as_int(context: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer, got {value!r}")
    return value


def _as_nonnegative_number(context: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{context} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{context} must be a finite non-negative number, got {value!r}")
    return number


def _parse_rules(raw: Any) -> CompareRules:
    defaults = CompareRules()
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ValueError(f"suite.rules must be a mapping, got {raw!r}")
    _reject_unknown_fields(raw, _RULE_FIELDS, "suite.rules")

    values: dict[str, float] = {}
    for rule_field in fields(CompareRules):
        if rule_field.name in raw:
            values[rule_field.name] = _as_nonnegative_number(
                f"suite.rules.{rule_field.name}", raw[rule_field.name]
            )
        else:
            values[rule_field.name] = float(getattr(defaults, rule_field.name))
    return CompareRules(**values)


def _resolve_config_path(base_dir: Path, raw: str) -> str:
    path = Path(raw)
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _validate_compare_rules(rules: CompareRules) -> None:
    if not isinstance(rules, CompareRules):
        raise ValueError(f"suite.rules must be a CompareRules instance, got {rules!r}")
    for rule_field in fields(CompareRules):
        _as_nonnegative_number(
            f"suite.rules.{rule_field.name}", getattr(rules, rule_field.name)
        )


def _validate_config(config: SuiteConfig) -> None:
    if not isinstance(config, SuiteConfig):
        raise ValueError(f"config must be a SuiteConfig, got {config!r}")
    _as_nonempty_str("suite.name", config.name)
    if config.target is not None:
        _as_nonempty_str("suite.target", config.target)

    if not isinstance(config.engines, list | tuple) or not config.engines:
        raise ValueError("suite.engines must be a non-empty list")
    seen_engines: set[str] = set()
    for engine in config.engines:
        if not isinstance(engine, str) or engine not in RUN_ENGINES:
            raise ValueError(
                f"suite.engines item {engine!r} is invalid; expected one of {RUN_ENGINES}"
            )
        if engine in seen_engines:
            raise ValueError(f"suite.engines contains duplicate engine {engine!r}")
        seen_engines.add(engine)

    rounds = _as_int("suite.rounds", config.rounds)
    if rounds < 1:
        raise ValueError(f"suite.rounds must be >= 1, got {rounds}")
    warmup_rounds = _as_int("suite.warmup_rounds", config.warmup_rounds)
    if warmup_rounds < 0 or warmup_rounds >= rounds:
        raise ValueError(
            f"suite.warmup_rounds must satisfy 0 <= warmup_rounds < rounds, got {warmup_rounds}"
        )

    _validate_compare_rules(config.rules)

    if not isinstance(config.cases, list | tuple) or not config.cases:
        raise ValueError("suite.cases must be a non-empty list")
    seen_cases: set[str] = set()
    for index, case in enumerate(config.cases):
        if not isinstance(case, SuiteCaseConfig):
            raise ValueError(f"suite.cases[{index}] must be a SuiteCaseConfig, got {case!r}")
        _validate_case_name(f"suite.cases[{index}].name", case.name)
        if case.name in seen_cases:
            raise ValueError(f"suite.cases contains duplicate case name {case.name!r}")
        seen_cases.add(case.name)
        _as_nonempty_str(f"suite.cases[{index}].scenario", case.scenario)
        if case.baseline is not None:
            _as_nonempty_str(f"suite.cases[{index}].baseline", case.baseline)


def load_suite(path: str | Path) -> SuiteConfig:
    """Load and validate a suite YAML file, resolving relative case paths."""
    suite_path = Path(path)
    text = suite_path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid suite YAML in {suite_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"suite file must contain a YAML mapping: {suite_path}")
    _reject_unknown_fields(raw, _TOP_LEVEL_FIELDS, f"suite file {suite_path}")

    for required in ("name", "engines", "cases"):
        if required not in raw:
            raise ValueError(f"suite file {suite_path} is missing required field {required!r}")

    name = _as_nonempty_str("suite.name", raw["name"])
    target_raw = raw.get("target")
    target = (
        None
        if target_raw is None
        else _as_nonempty_str("suite.target", target_raw)
    )

    engines_raw = raw["engines"]
    if not isinstance(engines_raw, list) or not engines_raw:
        raise ValueError(f"suite.engines must be a non-empty list, got {engines_raw!r}")
    engines: list[str] = []
    seen_engines: set[str] = set()
    for index, item in enumerate(engines_raw):
        if not isinstance(item, str) or item not in RUN_ENGINES:
            raise ValueError(
                f"suite.engines[{index}] must be one of {RUN_ENGINES}, got {item!r}"
            )
        if item not in seen_engines:
            engines.append(item)
            seen_engines.add(item)

    rounds = 1 if "rounds" not in raw else _as_int("suite.rounds", raw["rounds"])
    if rounds < 1:
        raise ValueError(f"suite.rounds must be >= 1, got {rounds}")
    warmup_rounds = (
        0
        if "warmup_rounds" not in raw
        else _as_int("suite.warmup_rounds", raw["warmup_rounds"])
    )
    if warmup_rounds < 0 or warmup_rounds >= rounds:
        raise ValueError(
            f"suite.warmup_rounds must satisfy 0 <= warmup_rounds < rounds, got {warmup_rounds}"
        )

    rules = _parse_rules(raw.get("rules"))

    cases_raw = raw["cases"]
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ValueError(f"suite.cases must be a non-empty list, got {cases_raw!r}")

    base_dir = suite_path.parent
    cases: list[SuiteCaseConfig] = []
    seen_cases: set[str] = set()
    for index, item in enumerate(cases_raw):
        if not isinstance(item, dict):
            raise ValueError(f"suite.cases[{index}] must be a mapping, got {item!r}")
        _reject_unknown_fields(item, _CASE_FIELDS, f"suite.cases[{index}]")
        for required in ("name", "scenario"):
            if required not in item:
                raise ValueError(f"suite.cases[{index}] is missing required field {required!r}")
        case_name = _validate_case_name(f"suite.cases[{index}].name", item["name"])
        if case_name in seen_cases:
            raise ValueError(f"suite.cases contains duplicate case name {case_name!r}")
        seen_cases.add(case_name)

        scenario_raw = _as_nonempty_str(
            f"suite.cases[{index}].scenario", item["scenario"]
        )
        baseline_raw = item.get("baseline")
        baseline: str | None
        if baseline_raw is None:
            baseline = None
        else:
            baseline_value = _as_nonempty_str(
                f"suite.cases[{index}].baseline", baseline_raw
            )
            baseline = _resolve_config_path(base_dir, baseline_value)
        cases.append(
            SuiteCaseConfig(
                name=case_name,
                scenario=_resolve_config_path(base_dir, scenario_raw),
                baseline=baseline,
            )
        )

    return SuiteConfig(
        name=name,
        engines=tuple(engines),
        cases=tuple(cases),
        target=target,
        rounds=rounds,
        warmup_rounds=warmup_rounds,
        rules=rules,
    )


def _round_to_int(value: float) -> int:
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def _median_latency_field(
    reports: list[BenchmarkReport], field_name: str
) -> LatencyStats | None:
    buckets = [getattr(report, field_name) for report in reports]
    if any(bucket is None for bucket in buckets):
        return None
    present = [bucket for bucket in buckets if bucket is not None]

    def _median(attribute: str) -> float:
        return float(statistics.median([getattr(bucket, attribute) for bucket in present]))

    return LatencyStats(
        count=_round_to_int(_median("count")),
        mean=_median("mean"),
        p50=_median("p50"),
        p95=_median("p95"),
        p99=_median("p99"),
        min=_median("min"),
        max=_median("max"),
    )


def aggregate_median_report(reports: list[BenchmarkReport]) -> BenchmarkReport:
    """Compute a field-wise median BenchmarkReport from non-empty measured rounds."""
    if not reports:
        raise ValueError("cannot aggregate an empty list of benchmark reports")

    def _median(attribute: str) -> float:
        return float(statistics.median([getattr(report, attribute) for report in reports]))

    def _median_int(attribute: str) -> int:
        return _round_to_int(_median(attribute))

    error_keys = sorted({key for report in reports for key in report.errors})
    errors: dict[str, int] = {}
    for key in error_keys:
        median_count = _round_to_int(
            float(statistics.median([int(report.errors.get(key, 0)) for report in reports]))
        )
        if median_count > 0:
            errors[key] = median_count

    first = reports[0]
    return BenchmarkReport(
        scenario=first.scenario,
        target_url=first.target_url,
        total_requests=_median_int("total_requests"),
        completed_requests=_median_int("completed_requests"),
        failed_requests=_median_int("failed_requests"),
        error_rate=_median("error_rate"),
        duration_s=_median("duration_s"),
        rps=_median("rps"),
        output_tokens_per_sec=_median("output_tokens_per_sec"),
        ttft_ms=_median_latency_field(reports, "ttft_ms"),
        itl_ms=_median_latency_field(reports, "itl_ms"),
        e2e_ms=_median_latency_field(reports, "e2e_ms"),
        errors=errors,
    )


def _redact_secret(text: str, secret: str | None) -> str:
    return redact_text(text, secret)


def _redact_value(value: Any, secret: str | None) -> Any:
    return redact_value(value, secret)


def _load_baseline_report(path: str) -> BenchmarkReport:
    baseline_path = Path(path)
    try:
        raw_text = baseline_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"baseline report not found: {baseline_path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read baseline report {baseline_path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"baseline report {baseline_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"baseline report {baseline_path} must be a JSON object, "
            f"got {type(data).__name__}"
        )
    try:
        return BenchmarkReport.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"baseline report {baseline_path} has a missing or invalid field: {exc!r}"
        ) from exc


def _ensure_writable_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise OSError(f"output path is not a directory: {path}")
    try:
        with tempfile.TemporaryFile(dir=path):
            pass
    except OSError as exc:
        raise OSError(f"output directory is not writable: {path}: {exc}") from exc


def _round_failure_message(engine: str, round_number: int, exc: Exception) -> str:
    detail = str(exc).strip() or type(exc).__name__
    return f"engine '{engine}' round {round_number} failed: {detail}"


def run_suite(
    config: SuiteConfig,
    *,
    out_dir: str | Path,
    target_url: str | None = None,
    api_key: str | None = None,
) -> SuiteReport:
    """Execute all (case, engine) cells, evaluate SLO gates, and write artifacts."""
    _validate_config(config)
    if target_url is not None and not isinstance(target_url, str):
        raise ValueError(f"suite target_url must be a string or None, got {target_url!r}")
    resolved_target = target_url or config.target
    if not isinstance(resolved_target, str) or not resolved_target.strip():
        raise ValueError(
            "suite target URL is required; provide 'target' in the suite YAML or --target"
        )

    engine_info: dict[str, EngineInfo] = {}
    for engine_name in config.engines:
        resolved_engine = resolve_engine(engine_name, mode="run")
        if not resolved_engine.available:
            raise EngineUnavailableError(f"engine '{engine_name}' is unavailable")
        engine_info[engine_name] = resolved_engine

    for case in config.cases:
        load_scenario(case.scenario)

    baselines: dict[str, BenchmarkReport] = {}
    for case in config.cases:
        if case.baseline is not None and case.baseline not in baselines:
            baselines[case.baseline] = _load_baseline_report(case.baseline)

    if not str(out_dir).strip():
        raise ValueError("out_dir must be a non-empty path")
    output_dir = Path(out_dir)
    runs_dir = output_dir / "runs"
    _ensure_writable_directory(output_dir)
    _ensure_writable_directory(runs_dir)

    results: list[SuiteCaseResult] = []
    rounds_measured = config.rounds - config.warmup_rounds
    for case in config.cases:
        for engine_name in config.engines:
            info = engine_info[engine_name]
            measured_reports: list[BenchmarkReport] = []
            report_paths: list[str] = []
            failures: list[str] = []

            for round_number in range(1, config.rounds + 1):
                is_warmup = round_number <= config.warmup_rounds
                report_path = (
                    runs_dir / f"{case.name}__{engine_name}__round_{round_number}.json"
                )
                if not report_path.resolve().is_relative_to(runs_dir.resolve()):
                    raise ValueError(
                        f"unsafe report path outside runs directory for case {case.name!r}"
                    )
                try:
                    round_report = run_with_engine(
                        info,
                        scenario_path=case.scenario,
                        target_url=resolved_target,
                        out_path=report_path,
                        api_key=api_key,
                    )
                    if not isinstance(round_report, BenchmarkReport):
                        raise EngineExecutionError(
                            f"engine '{engine_name}' returned an invalid report type "
                            f"({type(round_report).__name__})"
                        )
                except Exception as exc:
                    if not is_warmup:
                        failures.append(
                            _redact_secret(
                                _round_failure_message(engine_name, round_number, exc),
                                api_key,
                            )
                        )
                    continue
                report_paths.append(str(report_path))
                if not is_warmup:
                    measured_reports.append(round_report)

            if failures or not measured_reports:
                results.append(
                    SuiteCaseResult(
                        case=case.name,
                        engine=engine_name,
                        passed=False,
                        rounds_total=config.rounds,
                        rounds_measured=rounds_measured,
                        median_report=None,
                        compare=None,
                        failures=failures,
                        report_paths=report_paths,
                    )
                )
                continue

            median_report = aggregate_median_report(measured_reports)
            compare_result: CompareResult | None = None
            if case.baseline is not None:
                compare_result = compare_reports(
                    baselines[case.baseline], median_report, config.rules
                )
                failures = [
                    _redact_secret(failure, api_key)
                    for failure in compare_result.failures
                ]
                passed = compare_result.passed and not failures
            else:
                if not math.isfinite(median_report.error_rate):
                    failures = [
                        _redact_secret(
                            "error_rate regression: candidate error_rate is non-finite "
                            f"({median_report.error_rate}); fail-closed against limit "
                            f"{config.rules.max_error_rate:.4f}",
                            api_key,
                        )
                    ]
                elif median_report.error_rate > config.rules.max_error_rate:
                    failures = [
                        _redact_secret(
                            "error_rate regression: candidate "
                            f"{median_report.error_rate:.4f} > limit "
                            f"{config.rules.max_error_rate:.4f}",
                            api_key,
                        )
                    ]
                passed = not failures

            results.append(
                SuiteCaseResult(
                    case=case.name,
                    engine=engine_name,
                    passed=passed,
                    rounds_total=config.rounds,
                    rounds_measured=rounds_measured,
                    median_report=median_report,
                    compare=compare_result,
                    failures=failures,
                    report_paths=report_paths,
                )
            )

    suite_report = SuiteReport(
        name=config.name,
        target_url=resolved_target,
        engines=list(config.engines),
        rounds=config.rounds,
        warmup_rounds=config.warmup_rounds,
        passed=all(result.passed for result in results),
        results=results,
    )

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "report.md"
    summary_payload = _redact_value(suite_report.to_dict(), api_key)
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_payload = _redact_secret(render_suite_markdown(suite_report), api_key)
    markdown_path.write_text(markdown_payload, encoding="utf-8")
    return SuiteReport.from_dict(summary_payload) if api_key else suite_report


def _escape_table_cell(value: str) -> str:
    text = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def _format_metric(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_suite_markdown(report: SuiteReport) -> str:
    """Render a human-readable Markdown scoreboard for a SuiteReport."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Suite: {report.name}",
        "",
        f"**Status:** {status}",
        "",
        f"- Target: {report.target_url}",
        f"- Engines: {', '.join(report.engines) if report.engines else '-'}",
        f"- Rounds: {report.rounds} total, {report.warmup_rounds} warmup",
        "",
        "## Results",
        "",
        "| Case | Engine | Status | TTFT P95 (ms) | ITL P95 (ms) | tok/s | rps | error_rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for result in report.results:
        cell_status = "PASS" if result.passed else "FAIL"
        median = result.median_report
        ttft_p95 = median.ttft_ms.p95 if median is not None and median.ttft_ms else None
        itl_p95 = median.itl_ms.p95 if median is not None and median.itl_ms else None
        tok_s = median.output_tokens_per_sec if median is not None else None
        rps = median.rps if median is not None else None
        error_rate = median.error_rate if median is not None else None
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_table_cell(result.case),
                    _escape_table_cell(result.engine),
                    cell_status,
                    _format_metric(ttft_p95),
                    _format_metric(itl_p95),
                    _format_metric(tok_s),
                    _format_metric(rps),
                    _format_metric(error_rate, 4),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Failures", ""])
    failed_results: list[tuple[SuiteCaseResult, list[str]]] = []
    for result in report.results:
        reasons = list(result.failures)
        if not reasons and result.compare is not None:
            reasons = list(result.compare.failures)
        if reasons:
            failed_results.append((result, reasons))
    if not failed_results:
        lines.append("None.")
    else:
        for result, reasons in failed_results:
            lines.append(f"### {result.case} / {result.engine}")
            for failure in reasons:
                rendered_failure = failure.replace("\r\n", "\n").replace("\r", "\n")
                rendered_failure = rendered_failure.replace("\n", "\n  ")
                lines.append(f"- {rendered_failure}")
            lines.append("")

    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
