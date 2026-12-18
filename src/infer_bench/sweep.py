"""Concurrency ladder sweep and SLO capacity knee finder (V5)."""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from infer_bench._redaction import redact_text, redact_value
from infer_bench.engines import (
    EngineExecutionError,
    EngineUnavailableError,
    resolve_engine,
    run_with_engine,
)
from infer_bench.scenario import load_scenario
from infer_bench.schemas import (
    BenchmarkReport,
    SweepReport,
    SweepSloRules,
    SweepStepResult,
)

_POSITIVE_INT_RE = re.compile(r"[0-9]+")
_OPTIONAL_RULE_FIELDS = ("max_ttft_p95_ms", "max_itl_p95_ms", "max_e2e_p95_ms")


def _redact_secret(text: str, secret: str | None) -> str:
    return redact_text(text, secret)


def _redact_value(value: Any, secret: str | None) -> Any:
    return redact_value(value, secret)


def _ensure_writable_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise OSError(f"output path is not a directory: {path}")
    try:
        with tempfile.TemporaryFile(dir=path):
            pass
    except OSError as exc:
        raise OSError(f"output directory is not writable: {path}: {exc}") from exc


def _validate_concurrencies(concurrencies: Iterable[int]) -> list[int]:
    if isinstance(concurrencies, str | bytes) or not isinstance(concurrencies, Iterable):
        raise ValueError("concurrencies must be a non-empty list of positive integers")
    items = list(concurrencies)
    if not items:
        raise ValueError("concurrencies must not be empty")

    seen: set[int] = set()
    for index, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(
                f"concurrencies[{index}] must be a positive integer, got {item!r}"
            )
        if item <= 0:
            raise ValueError(f"concurrencies[{index}] must be > 0, got {item}")
        if item in seen:
            raise ValueError(f"concurrencies contains duplicate value {item}")
        seen.add(item)
    return sorted(items)


def _validate_rules(rules: SweepSloRules) -> None:
    if not isinstance(rules, SweepSloRules):
        raise ValueError(f"rules must be a SweepSloRules instance, got {rules!r}")
    for field_name in _OPTIONAL_RULE_FIELDS:
        value = getattr(rules, field_name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(
                f"rules.{field_name} must be a finite non-negative number or None, got {value!r}"
            )
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(
                f"rules.{field_name} must be a finite non-negative number, got {value!r}"
            )

    error_rate = rules.max_error_rate
    if isinstance(error_rate, bool) or not isinstance(error_rate, int | float):
        raise ValueError(
            "rules.max_error_rate must be a finite non-negative number, "
            f"got {error_rate!r}"
        )
    if not math.isfinite(float(error_rate)) or float(error_rate) < 0.0:
        raise ValueError(
            f"rules.max_error_rate must be a finite non-negative number, got {error_rate!r}"
        )


def parse_concurrencies(raw: str) -> list[int]:
    """Parse a comma-separated list of unique positive integers, sorted ascending."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("concurrencies must be a non-empty comma-separated list")

    values: list[int] = []
    seen: set[int] = set()
    for item in raw.split(","):
        token = item.strip()
        if not token:
            raise ValueError(f"concurrencies contains an empty item: {raw!r}")
        if _POSITIVE_INT_RE.fullmatch(token) is None:
            raise ValueError(
                f"concurrencies item must be a positive integer, got {token!r}"
            )
        value = int(token)
        if value <= 0:
            raise ValueError(f"concurrencies item must be > 0, got {token!r}")
        if value in seen:
            raise ValueError(f"concurrencies contains duplicate value {value}")
        seen.add(value)
        values.append(value)
    return sorted(values)


def evaluate_step_slo(report: BenchmarkReport, rules: SweepSloRules) -> list[str]:
    """Return all absolute SLO violations for one step report (empty list means PASS)."""
    failures: list[str] = []
    if not math.isfinite(report.error_rate):
        failures.append(
            f"error_rate is non-finite ({report.error_rate}); "
            f"max_error_rate {rules.max_error_rate:.4f} cannot be verified (fail-closed)"
        )
    elif report.error_rate > rules.max_error_rate:
        failures.append(
            f"error_rate {report.error_rate:.4f} > max_error_rate {rules.max_error_rate:.4f}"
        )

    latency_buckets = (
        ("ttft_ms", report.ttft_ms, rules.max_ttft_p95_ms),
        ("itl_ms", report.itl_ms, rules.max_itl_p95_ms),
        ("e2e_ms", report.e2e_ms, rules.max_e2e_p95_ms),
    )
    for name, stats, limit in latency_buckets:
        if limit is None:
            continue
        if stats is None:
            failures.append(
                f"{name}.p95 is unavailable; limit {limit:.2f} ms cannot be verified "
                "(fail-closed)"
            )
        elif not math.isfinite(stats.p95):
            failures.append(
                f"{name}.p95 is non-finite ({stats.p95}); limit {limit:.2f} ms cannot be verified "
                "(fail-closed)"
            )
        elif stats.p95 > limit:
            failures.append(f"{name}.p95 {stats.p95:.2f} ms > max {limit:.2f} ms")
    return failures


def _preserved_scenario_mapping(scenario_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"scenario file must contain a YAML mapping: {scenario_path}")
    return raw


def run_sweep(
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
    """Run concurrency ladder steps, compute SLO capacity knee, and write artifacts."""
    ordered_concurrencies = _validate_concurrencies(concurrencies)
    effective_rules = SweepSloRules() if rules is None else rules
    _validate_rules(effective_rules)

    if not isinstance(target_url, str) or not target_url.strip():
        raise ValueError("target_url must be a non-empty string")
    if not isinstance(out_dir, str | Path) or not str(out_dir).strip():
        raise ValueError("out_dir must be a non-empty path")

    scenario_file = Path(scenario_path)
    scenario = load_scenario(scenario_file)
    scenario_mapping = _preserved_scenario_mapping(scenario_file)
    resolved_engine = resolve_engine(engine, mode="run", engine_bin=engine_bin)
    if not resolved_engine.available:
        raise EngineUnavailableError(f"engine '{resolved_engine.name}' is unavailable")

    output_dir = Path(out_dir)
    steps_dir = output_dir / "steps"
    _ensure_writable_directory(output_dir)
    _ensure_writable_directory(steps_dir)

    steps: list[SweepStepResult] = []
    stopped_early = False
    with tempfile.TemporaryDirectory(prefix="infer-bench-sweep-") as temp_root:
        temp_dir = Path(temp_root)
        step_scenarios: dict[int, Path] = {}
        for concurrency in ordered_concurrencies:
            step_mapping = dict(scenario_mapping)
            step_mapping["max_concurrency"] = concurrency
            step_scenario_path = temp_dir / f"scenario_c{concurrency}.yaml"
            step_scenario_path.write_text(
                yaml.safe_dump(step_mapping, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            step_scenarios[concurrency] = step_scenario_path

        for index, concurrency in enumerate(ordered_concurrencies):
            step_report_path = steps_dir / f"c{concurrency}.json"
            try:
                step_report = run_with_engine(
                    resolved_engine,
                    scenario_path=step_scenarios[concurrency],
                    target_url=target_url,
                    out_path=step_report_path,
                    api_key=api_key,
                )
                if not isinstance(step_report, BenchmarkReport):
                    raise EngineExecutionError(
                        f"engine '{resolved_engine.name}' returned an invalid report type "
                        f"({type(step_report).__name__})"
                    )
            except Exception as exc:
                detail = str(exc).strip() or type(exc).__name__
                failures = [
                    _redact_secret(
                        f"engine '{resolved_engine.name}' concurrency {concurrency} failed: "
                        f"{detail}",
                        api_key,
                    )
                ]
                step = SweepStepResult(
                    concurrency=concurrency,
                    passed=False,
                    report=None,
                    failures=failures,
                    report_path=None,
                )
            else:
                failures = [
                    _redact_secret(failure, api_key)
                    for failure in evaluate_step_slo(step_report, effective_rules)
                ]
                step = SweepStepResult(
                    concurrency=concurrency,
                    passed=not failures,
                    report=step_report,
                    failures=failures,
                    report_path=str(step_report_path),
                )

            steps.append(step)
            if (
                stop_on_violation
                and not step.passed
                and index < len(ordered_concurrencies) - 1
            ):
                stopped_early = True
                break

    passed_steps = [step for step in steps if step.passed and step.report is not None]
    max_safe_concurrency = (
        max(step.concurrency for step in passed_steps) if passed_steps else None
    )
    peak_safe_tok_s = (
        float(max(step.report.output_tokens_per_sec for step in passed_steps))
        if passed_steps
        else 0.0
    )

    report = SweepReport(
        scenario=scenario.name,
        engine=resolved_engine.name,
        target_url=target_url,
        concurrencies=ordered_concurrencies,
        rules=effective_rules,
        stopped_early=stopped_early,
        max_safe_concurrency=max_safe_concurrency,
        peak_safe_tok_s=peak_safe_tok_s,
        steps=steps,
    )

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "report.md"
    summary_payload = _redact_value(report.to_dict(), api_key)
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_payload = _redact_secret(render_sweep_markdown(report), api_key)
    markdown_path.write_text(markdown_payload, encoding="utf-8")
    return SweepReport.from_dict(summary_payload) if api_key else report


def _escape_table_cell(value: str) -> str:
    text = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def _format_metric(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_sweep_markdown(report: SweepReport) -> str:
    """Render a human-readable Markdown capacity scoreboard for a SweepReport."""
    safe_concurrency = (
        "none" if report.max_safe_concurrency is None else str(report.max_safe_concurrency)
    )
    limits = [f"error_rate <= {report.rules.max_error_rate:.4f}"]
    for label, value in (
        ("TTFT P95", report.rules.max_ttft_p95_ms),
        ("ITL P95", report.rules.max_itl_p95_ms),
        ("E2E P95", report.rules.max_e2e_p95_ms),
    ):
        if value is not None:
            limits.append(f"{label} <= {value:.2f} ms")

    lines = [
        f"# Sweep: {report.scenario}",
        "",
        f"- Scenario: {report.scenario}",
        f"- Engine: {report.engine}",
        f"- Target: {report.target_url}",
        f"- max_safe_concurrency: {safe_concurrency}",
        f"- peak_safe_tok_s: {report.peak_safe_tok_s:.2f}",
        f"- stopped_early: {'true' if report.stopped_early else 'false'}",
        f"- SLO limits: {', '.join(limits)}",
        "",
        "## Steps",
        "",
        "| Concurrency | Status | TTFT P95 (ms) | ITL P95 (ms) | E2E P95 (ms) "
        "| tok/s | rps | error_rate | Failure Reasons |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for step in report.steps:
        step_report = step.report
        ttft_p95 = (
            step_report.ttft_ms.p95
            if step_report is not None and step_report.ttft_ms is not None
            else None
        )
        itl_p95 = (
            step_report.itl_ms.p95
            if step_report is not None and step_report.itl_ms is not None
            else None
        )
        e2e_p95 = (
            step_report.e2e_ms.p95
            if step_report is not None and step_report.e2e_ms is not None
            else None
        )
        tok_s = step_report.output_tokens_per_sec if step_report is not None else None
        rps = step_report.rps if step_report is not None else None
        error_rate = step_report.error_rate if step_report is not None else None
        reasons = "; ".join(step.failures) if step.failures else "-"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(step.concurrency),
                    "PASS" if step.passed else "FAIL",
                    _format_metric(ttft_p95),
                    _format_metric(itl_p95),
                    _format_metric(e2e_p95),
                    _format_metric(tok_s),
                    _format_metric(rps),
                    _format_metric(error_rate, 4),
                    _escape_table_cell(reasons),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Failures", ""])
    failed_steps = [step for step in report.steps if step.failures]
    if not failed_steps:
        lines.append("None.")
    else:
        for step in failed_steps:
            lines.append(f"### concurrency {step.concurrency}")
            for failure in step.failures:
                normalized = failure.replace("\r\n", "\n").replace("\r", "\n")
                first, *rest = normalized.split("\n")
                lines.append(f"- {first}")
                for continuation in rest:
                    lines.append(f"  {continuation}")
            lines.append("")

    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
