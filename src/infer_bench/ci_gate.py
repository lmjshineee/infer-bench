"""CI quality gate exporters (JUnit XML + GitHub Actions Markdown) (V6C)."""

from __future__ import annotations

import html
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from infer_bench.schemas import CiGateSummary, SuiteCaseResult, SuiteReport, SweepReport

_XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8"?>'
_COMPARE_FIELDS = frozenset({"passed", "failures", "metrics"})
_SUITE_MARKERS = frozenset({"results", "engines", "rounds"})
_SWEEP_MARKERS = frozenset({"steps", "concurrencies", "rules"})


@dataclass(slots=True)
class _JUnitCase:
    name: str
    failures: list[str]


def _redact(text: str, api_key: str | None) -> str:
    if api_key:
        return text.replace(api_key, "***")
    return text


def _sanitize_text(text: str) -> str:
    cleaned: list[str] = []
    for char in text:
        code = ord(char)
        if char in "\t\n\r":
            cleaned.append(char)
            continue
        if code < 0x20 or 0x7F <= code <= 0x9F:
            continue
        if 0xD800 <= code <= 0xDFFF or code in (0xFFFE, 0xFFFF):
            continue
        cleaned.append(char)
    return "".join(cleaned)


def _clean_text(value: Any, api_key: str | None) -> str:
    return _sanitize_text(_redact(str(value), api_key))


def _clean_markdown_text(value: Any, api_key: str | None) -> str:
    return _clean_text(value, api_key).replace("\r\n", "\n").replace("\r", "\n")


def _md_cell(value: Any, api_key: str | None) -> str:
    text = html.escape(_clean_markdown_text(value, api_key), quote=False)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("\n", "<br>")


def _md_inline(value: Any, api_key: str | None) -> str:
    return html.escape(_clean_markdown_text(value, api_key), quote=False).replace("\n", "<br>")


def _md_heading(value: Any, api_key: str | None) -> str:
    return html.escape(_clean_markdown_text(value, api_key), quote=False).replace("\n", " ")


def _format_scalar(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _format_optional(value: Any, digits: int = 2) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "-"
    return f"{float(value):.{digits}f}"


def _nested_p95(report: Any, field_name: str) -> Any:
    if not isinstance(report, dict):
        return None
    stats = report.get(field_name)
    if not isinstance(stats, dict):
        return None
    return stats.get("p95")


def _suite_case_messages(result: SuiteCaseResult) -> list[str]:
    messages = list(result.failures)
    if not messages and result.compare is not None:
        messages = list(result.compare.failures)
    if not messages:
        messages = [f"{result.case} / {result.engine}: suite case failed"]
    return messages


def _detect_kind(payload: dict[str, Any]) -> str:
    has_suite = any(key in payload for key in _SUITE_MARKERS)
    has_sweep = any(key in payload for key in _SWEEP_MARKERS)
    if has_suite and has_sweep:
        raise ValueError("payload matches both suite and sweep report structures")
    if has_suite:
        return "suite"
    if has_sweep:
        return "sweep"
    if all(key in payload for key in _COMPARE_FIELDS):
        return "compare"
    raise ValueError("unrecognized CI gate payload structure")


def evaluate_ci_gate(
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> CiGateSummary:
    """Evaluate a compare, suite, or sweep JSON payload into a redacted CiGateSummary."""
    if not isinstance(payload, dict):
        raise ValueError(f"payload must be a JSON object, got {type(payload).__name__}")

    kind = _detect_kind(payload)
    if kind == "compare":
        passed = payload["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"compare.passed must be a bool, got {passed!r}")
        failures_raw = payload["failures"]
        if not isinstance(failures_raw, list):
            raise ValueError("compare.failures must be a list")
        failures = [_clean_text(item, api_key) for item in failures_raw]
        metrics = payload["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError("compare.metrics must be a dict")
        return CiGateSummary(
            kind="compare",
            title=_clean_text("Compare gate", api_key),
            passed=passed,
            total_checks=max(len(metrics), len(failures), 1),
            failed_checks=len(failures),
            failures=failures,
        )

    if kind == "suite":
        try:
            report = SuiteReport.from_dict(payload)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid suite payload: {exc}") from exc
        failures: list[str] = []
        for result in report.results:
            if result.passed:
                continue
            failures.extend(
                _clean_text(message, api_key) for message in _suite_case_messages(result)
            )
        return CiGateSummary(
            kind="suite",
            title=_clean_text(report.name or "Suite", api_key),
            passed=report.passed,
            total_checks=len(report.results),
            failed_checks=sum(1 for result in report.results if not result.passed),
            failures=failures,
        )

    try:
        sweep_report = SweepReport.from_dict(payload)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid sweep payload: {exc}") from exc
    sweep_failures: list[str] = []
    for step in sweep_report.steps:
        if step.passed:
            continue
        messages = list(step.failures) or [f"concurrency {step.concurrency}: SLO check failed"]
        sweep_failures.extend(_clean_text(message, api_key) for message in messages)
    return CiGateSummary(
        kind="sweep",
        title=_clean_text(sweep_report.scenario or "Sweep", api_key),
        passed=sweep_report.max_safe_concurrency is not None,
        total_checks=len(sweep_report.steps),
        failed_checks=sum(1 for step in sweep_report.steps if not step.passed),
        failures=sweep_failures,
    )


def _compare_cases(
    summary: CiGateSummary,
    payload: dict[str, Any],
    api_key: str | None,
) -> list[_JUnitCase]:
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    metric_names = list(metrics.keys()) if isinstance(metrics, dict) else []
    target_cases = max(summary.total_checks, summary.failed_checks, 1)
    cases: list[_JUnitCase] = []
    for index in range(summary.failed_checks):
        message = (
            summary.failures[index]
            if index < len(summary.failures)
            else f"compare check {index + 1} failed"
        )
        cases.append(
            _JUnitCase(
                name=_clean_text(f"compare failure {index + 1}", api_key),
                failures=[_clean_text(message, api_key)],
            )
        )
    while len(cases) < target_cases:
        index = len(cases) - summary.failed_checks
        name = (
            f"metric {metric_names[index]}"
            if index < len(metric_names)
            else f"compare check {len(cases) + 1}"
        )
        cases.append(_JUnitCase(name=_clean_text(name, api_key), failures=[]))
    return cases


def _suite_cases(payload: dict[str, Any], api_key: str | None) -> list[_JUnitCase]:
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        return []
    cases: list[_JUnitCase] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        case_name = str(item.get("case", "case"))
        engine = str(item.get("engine", "engine"))
        name = _clean_text(f"{case_name} [{engine}]", api_key)
        messages: list[str] = []
        if item.get("passed") is False:
            raw_failures = item.get("failures")
            if isinstance(raw_failures, list):
                messages = [_clean_text(message, api_key) for message in raw_failures]
            compare = item.get("compare")
            if not messages and isinstance(compare, dict):
                compare_failures = compare.get("failures")
                if isinstance(compare_failures, list):
                    messages = [
                        _clean_text(message, api_key) for message in compare_failures
                    ]
            if not messages:
                messages = [_clean_text(f"{case_name} / {engine}: suite case failed", api_key)]
        cases.append(_JUnitCase(name=name, failures=messages))
    return cases


def _sweep_cases(payload: dict[str, Any], api_key: str | None) -> list[_JUnitCase]:
    steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(steps, list):
        return []
    cases: list[_JUnitCase] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        concurrency = item.get("concurrency", "?")
        name = _clean_text(f"concurrency {concurrency}", api_key)
        messages: list[str] = []
        if item.get("passed") is False:
            raw_failures = item.get("failures")
            if isinstance(raw_failures, list):
                messages = [_clean_text(message, api_key) for message in raw_failures]
            if not messages:
                messages = [
                    _clean_text(f"concurrency {concurrency}: SLO check failed", api_key)
                ]
        cases.append(_JUnitCase(name=name, failures=messages))
    return cases


def _normalize_cases(
    records: list[_JUnitCase],
    summary: CiGateSummary,
    *,
    prefix: str,
    api_key: str | None,
) -> list[_JUnitCase]:
    target_cases = max(summary.total_checks, summary.failed_checks, 1)
    cases = list(records[:target_cases])
    while len(cases) < target_cases:
        cases.append(
            _JUnitCase(
                name=_clean_text(f"{prefix} {len(cases) + 1}", api_key),
                failures=[],
            )
        )

    failed_indices = [index for index, case in enumerate(cases) if case.failures]
    expected_failures = summary.failed_checks
    if len(failed_indices) > expected_failures:
        for index in failed_indices[expected_failures:]:
            cases[index] = _JUnitCase(name=cases[index].name, failures=[])
    elif len(failed_indices) < expected_failures:
        message_index = 0
        for index, case in enumerate(cases):
            if len(failed_indices) >= expected_failures:
                break
            if case.failures:
                continue
            message = (
                summary.failures[message_index]
                if message_index < len(summary.failures)
                else f"{case.name} failed"
            )
            message_index += 1
            cases[index] = _JUnitCase(
                name=case.name,
                failures=[_clean_text(message, api_key)],
            )
            failed_indices.append(index)
    return cases


def render_junit_xml(
    summary: CiGateSummary,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> str:
    """Render valid, control-char-sanitized, secret-redacted JUnit XML."""
    if summary.kind == "suite":
        records = _suite_cases(payload, api_key)
        prefix = "suite check"
    elif summary.kind == "sweep":
        records = _sweep_cases(payload, api_key)
        prefix = "sweep check"
    else:
        records = _compare_cases(summary, payload, api_key)
        prefix = "compare check"

    cases = _normalize_cases(records, summary, prefix=prefix, api_key=api_key)
    suite = ET.Element(
        "testsuite",
        {
            "name": _clean_text(summary.title or "CI gate", api_key),
            "tests": str(len(cases)),
            "failures": str(summary.failed_checks),
            "errors": "0",
            "skipped": "0",
            "time": "0",
        },
    )
    for case in cases:
        testcase = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": _clean_text(f"infer-bench.{summary.kind}", api_key),
                "name": case.name or "check",
                "time": "0",
            },
        )
        if case.failures:
            failure_text = case.failures[0]
            failure = ET.SubElement(
                testcase,
                "failure",
                {"message": failure_text, "type": "failure"},
            )
            failure.text = failure_text

    return _XML_DECLARATION + "\n" + ET.tostring(suite, encoding="unicode") + "\n"


def _append_compare_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    lines.extend(["", "## Metrics", "", "| Metric | Value |", "| --- | --- |"])
    if isinstance(metrics, dict) and metrics:
        for key in sorted(metrics, key=lambda item: str(item)):
            rendered_key = _md_cell(str(key), api_key)
            rendered_value = _md_cell(_format_scalar(metrics[key]), api_key)
            lines.append(f"| {rendered_key} | {rendered_value} |")
    else:
        lines.append("| - | - |")


def _append_suite_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    results = payload.get("results") if isinstance(payload, dict) else None
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Case | Engine | Status | Rounds | TTFT P95 (ms) | ITL P95 (ms) "
            "| E2E P95 (ms) | tok/s | rps | error_rate |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if not isinstance(results, list) or not results:
        lines.append("| - | - | - | - | - | - | - | - | - | - |")
        return
    for item in results:
        if not isinstance(item, dict):
            continue
        median = item.get("median_report")
        status = "PASS" if item.get("passed") is True else "FAIL"
        rounds = f"{item.get('rounds_measured', '-')}/{item.get('rounds_total', '-')}"
        row = [
            _md_cell(item.get("case", "-"), api_key),
            _md_cell(item.get("engine", "-"), api_key),
            status,
            _md_cell(rounds, api_key),
            _md_cell(_format_optional(_nested_p95(median, "ttft_ms")), api_key),
            _md_cell(_format_optional(_nested_p95(median, "itl_ms")), api_key),
            _md_cell(_format_optional(_nested_p95(median, "e2e_ms")), api_key),
            _md_cell(
                _format_optional(
                    median.get("output_tokens_per_sec") if isinstance(median, dict) else None
                ),
                api_key,
            ),
            _md_cell(
                _format_optional(median.get("rps") if isinstance(median, dict) else None),
                api_key,
            ),
            _md_cell(
                _format_optional(
                    median.get("error_rate") if isinstance(median, dict) else None,
                    digits=4,
                ),
                api_key,
            ),
        ]
        lines.append("| " + " | ".join(row) + " |")


def _append_sweep_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    if isinstance(payload, dict):
        max_safe = payload.get("max_safe_concurrency")
        max_safe_text = "none" if max_safe is None else str(max_safe)
        lines.extend(
            [
                "",
                f"- Max safe concurrency: {_md_inline(max_safe_text, api_key)}",
                f"- Peak safe tok/s: "
                f"{_md_inline(_format_optional(payload.get('peak_safe_tok_s')), api_key)}",
                f"- Stopped early: "
                f"{_md_inline(_format_scalar(payload.get('stopped_early')), api_key)}",
            ]
        )
    steps = payload.get("steps") if isinstance(payload, dict) else None
    lines.extend(
        [
            "",
            "## Steps",
            "",
            "| Concurrency | Status | TTFT P95 (ms) | ITL P95 (ms) | E2E P95 (ms) "
            "| tok/s | rps | error_rate | Failure Reasons |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    if not isinstance(steps, list) or not steps:
        lines.append("| - | - | - | - | - | - | - | - | - |")
        return
    for item in steps:
        if not isinstance(item, dict):
            continue
        report = item.get("report")
        raw_failures = item.get("failures")
        if isinstance(raw_failures, list) and raw_failures:
            reasons = "; ".join(str(reason) for reason in raw_failures)
        else:
            reasons = "-"
        status = "PASS" if item.get("passed") is True else "FAIL"
        row = [
            _md_cell(item.get("concurrency", "-"), api_key),
            status,
            _md_cell(_format_optional(_nested_p95(report, "ttft_ms")), api_key),
            _md_cell(_format_optional(_nested_p95(report, "itl_ms")), api_key),
            _md_cell(_format_optional(_nested_p95(report, "e2e_ms")), api_key),
            _md_cell(
                _format_optional(
                    report.get("output_tokens_per_sec") if isinstance(report, dict) else None
                ),
                api_key,
            ),
            _md_cell(
                _format_optional(report.get("rps") if isinstance(report, dict) else None),
                api_key,
            ),
            _md_cell(
                _format_optional(
                    report.get("error_rate") if isinstance(report, dict) else None,
                    digits=4,
                ),
                api_key,
            ),
            _md_cell(reasons, api_key),
        ]
        lines.append("| " + " | ".join(row) + " |")


def render_github_summary(
    summary: CiGateSummary,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> str:
    """Render a GitHub Actions Step Summary / PR comment Markdown report."""
    status = "PASS" if summary.passed else "FAIL"
    lines = [
        f"# {_md_heading(summary.title or 'CI gate', api_key)}",
        "",
        f"**Status:** {status}",
        "",
        f"- Kind: {_md_inline(summary.kind, api_key)}",
        f"- Checks: {summary.total_checks} total, {summary.failed_checks} failed",
    ]
    if summary.kind == "suite":
        _append_suite_markdown(lines, payload, api_key)
    elif summary.kind == "sweep":
        _append_sweep_markdown(lines, payload, api_key)
    else:
        _append_compare_markdown(lines, payload, api_key)

    lines.extend(["", "## Failures", ""])
    if summary.failures:
        for failure in summary.failures:
            lines.append(f"- {_md_inline(failure, api_key)}")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def export_ci_gate(
    input_path: str | Path,
    *,
    junit_out: str | Path | None = None,
    markdown_out: str | Path | None = None,
    api_key: str | None = None,
) -> CiGateSummary:
    """Load a report JSON artifact, evaluate CI gate, and write JUnit/Markdown files."""
    source_path = Path(input_path)
    raw = source_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"CI gate input {source_path} is not valid JSON: {exc}") from exc
    summary = evaluate_ci_gate(payload, api_key=api_key)

    junit_path = str(junit_out) if junit_out is not None else None
    markdown_path = str(markdown_out) if markdown_out is not None else None
    if junit_out is not None:
        destination = Path(junit_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            render_junit_xml(summary, payload, api_key=api_key),
            encoding="utf-8",
        )
    if markdown_out is not None:
        destination = Path(markdown_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            render_github_summary(summary, payload, api_key=api_key),
            encoding="utf-8",
        )
    return replace(summary, junit_xml_path=junit_path, markdown_path=markdown_path)
