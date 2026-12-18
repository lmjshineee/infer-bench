"""CI quality gate exporters (JUnit XML + GitHub Actions Markdown) (V6C)."""

from __future__ import annotations

import html
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from infer_bench._redaction import redact_text
from infer_bench.schemas import (
    CalibrationReport,
    CiGateSummary,
    ParityReport,
    SuiteCaseResult,
    SuiteReport,
    SweepReport,
)

_XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8"?>'
_COMPARE_FIELDS_METRICS = frozenset({"passed", "failures", "metrics"})
_COMPARE_FIELDS_DELTAS = frozenset({"passed", "failures", "deltas"})
_CALIBRATION_MARKERS = frozenset(
    {"base_profile", "calibrated_profile_id", "before_parity", "after_parity"}
)
_PARITY_MARKERS = frozenset({"measured_source", "simulated_source", "cost_model_version"})
_SUITE_MARKERS = frozenset({"results", "engines", "rounds"})
_SWEEP_MARKERS = frozenset({"steps", "concurrencies", "rules"})


@dataclass(slots=True)
class _JUnitCase:
    name: str
    failures: list[str]


def _redact(text: str, api_key: str | None) -> str:
    return redact_text(text, api_key)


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


def _compare_metrics_dict(payload: dict[str, Any]) -> Any:
    if "metrics" in payload:
        return payload["metrics"]
    return payload.get("deltas")


def _detect_kind(payload: dict[str, Any]) -> str:
    has_calibration = any(key in payload for key in _CALIBRATION_MARKERS)
    has_parity = any(key in payload for key in _PARITY_MARKERS)
    has_suite = any(key in payload for key in _SUITE_MARKERS)
    has_sweep = any(key in payload for key in _SWEEP_MARKERS)
    if has_calibration:
        if has_suite:
            raise ValueError("payload matches both calibration and suite report structures")
        if "concurrencies" in payload:
            raise ValueError("payload matches both calibration and sweep report structures")
        if "cost_model_version" in payload:
            raise ValueError("payload matches both calibration and parity report structures")
        return "calibration"
    if has_parity and has_suite:
        raise ValueError("payload matches both parity and suite report structures")
    if has_parity and "concurrencies" in payload:
        raise ValueError("payload matches both parity and sweep report structures")
    if has_parity:
        return "parity"
    if has_suite and has_sweep:
        raise ValueError("payload matches both suite and sweep report structures")
    if has_suite:
        return "suite"
    if has_sweep:
        return "sweep"
    if _COMPARE_FIELDS_METRICS.issubset(payload) or _COMPARE_FIELDS_DELTAS.issubset(payload):
        return "compare"
    raise ValueError("unrecognized CI gate payload structure")


def _validate_calibration_scores(cal: CalibrationReport) -> None:
    for label, score in (("before_score", cal.before_score), ("after_score", cal.after_score)):
        if not math.isfinite(score.fit_mape_pct) or not math.isfinite(score.max_abs_err_pct):
            raise ValueError(f"invalid calibration payload: {label} contains non-finite values")
        if score.holdout_mape_pct is not None and not math.isfinite(score.holdout_mape_pct):
            raise ValueError(
                f"invalid calibration payload: {label}.holdout_mape_pct must be finite"
            )


def evaluate_ci_gate(
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> CiGateSummary:
    """Evaluate a compare, suite, sweep, parity, or calibration JSON payload into CiGateSummary."""
    if not isinstance(payload, dict):
        raise ValueError(f"payload must be a JSON object, got {type(payload).__name__}")

    kind = _detect_kind(payload)
    if kind == "calibration":
        try:
            cal = CalibrationReport.from_dict(payload)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid calibration payload: {exc}") from exc
        if (
            not cal.measured_source.strip()
            or not cal.simulated_source.strip()
            or not cal.base_profile.strip()
            or not cal.calibrated_profile_id.strip()
        ):
            raise ValueError(
                "invalid calibration payload: measured_source, simulated_source, "
                "base_profile, and calibrated_profile_id must be non-empty"
            )
        _validate_calibration_scores(cal)
        raw_failures = list(cal.failures)
        if not raw_failures and not cal.passed:
            raw_failures = list(cal.after_parity.failures)
        cal_failures = [_clean_text(item, api_key) for item in raw_failures]
        if not cal.passed and not cal_failures:
            cal_failures = [_clean_text("calibration gate failed", api_key)]
        failed_checks = 0 if cal.passed else len(cal_failures)
        after_parity = cal.after_parity
        if after_parity.kind == "single":
            base_checks = len(after_parity.deltas)
        else:
            base_checks = sum(max(len(step.deltas), 1) for step in after_parity.steps)
        return CiGateSummary(
            kind="calibration",
            title=_clean_text(cal.title or cal.calibrated_profile_id or "Calibration", api_key),
            passed=cal.passed,
            total_checks=max(base_checks, failed_checks, 1),
            failed_checks=failed_checks,
            failures=cal_failures,
        )

    if kind == "parity":
        try:
            parity_report = ParityReport.from_dict(payload)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid parity payload: {exc}") from exc
        if (
            not parity_report.measured_source.strip()
            or not parity_report.simulated_source.strip()
            or not parity_report.cost_model_version.strip()
        ):
            raise ValueError(
                "invalid parity payload: measured_source, simulated_source, "
                "and cost_model_version must be non-empty"
            )
        parity_failures = [_clean_text(item, api_key) for item in parity_report.failures]
        if not parity_report.passed and not parity_failures:
            parity_failures = [_clean_text("parity gate failed", api_key)]
        failed_checks = 0 if parity_report.passed else len(parity_failures)
        if parity_report.kind == "single":
            base_checks = len(parity_report.deltas)
        else:
            base_checks = sum(max(len(step.deltas), 1) for step in parity_report.steps)
        return CiGateSummary(
            kind="parity",
            title=_clean_text(parity_report.title or "Parity", api_key),
            passed=parity_report.passed,
            total_checks=max(base_checks, failed_checks, 1),
            failed_checks=failed_checks,
            failures=parity_failures,
        )

    if kind == "compare":
        passed = payload["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"compare.passed must be a bool, got {passed!r}")
        failures_raw = payload["failures"]
        if not isinstance(failures_raw, list):
            raise ValueError("compare.failures must be a list")
        failures = [_clean_text(item, api_key) for item in failures_raw]
        metrics = _compare_metrics_dict(payload)
        if not isinstance(metrics, dict):
            field_name = "metrics" if "metrics" in payload else "deltas"
            raise ValueError(f"compare.{field_name} must be a dict")
        if not passed and not failures:
            failures = [_clean_text("compare gate failed", api_key)]
        failed_checks = 0 if passed else len(failures)
        return CiGateSummary(
            kind="compare",
            title=_clean_text("Compare gate", api_key),
            passed=passed,
            total_checks=max(len(metrics), failed_checks, 1),
            failed_checks=failed_checks,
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
        failed_checks = sum(1 for result in report.results if not result.passed)
        if not report.passed and failed_checks == 0:
            if not failures:
                failures = [_clean_text("suite gate failed", api_key)]
            failed_checks = 1
        return CiGateSummary(
            kind="suite",
            title=_clean_text(report.name or "Suite", api_key),
            passed=report.passed,
            total_checks=max(len(report.results), failed_checks, 1),
            failed_checks=failed_checks,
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
    sweep_passed = sweep_report.max_safe_concurrency is not None
    failed_checks = sum(1 for step in sweep_report.steps if not step.passed)
    if not sweep_passed and failed_checks == 0:
        if not sweep_failures:
            sweep_failures = [
                _clean_text("sweep gate failed: no safe concurrency found", api_key)
            ]
        failed_checks = 1
    return CiGateSummary(
        kind="sweep",
        title=_clean_text(sweep_report.scenario or "Sweep", api_key),
        passed=sweep_passed,
        total_checks=max(len(sweep_report.steps), failed_checks, 1),
        failed_checks=failed_checks,
        failures=sweep_failures,
    )


def _compare_cases(
    summary: CiGateSummary,
    payload: dict[str, Any],
    api_key: str | None,
) -> list[_JUnitCase]:
    metrics = _compare_metrics_dict(payload) if isinstance(payload, dict) else None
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


def _parity_cases(
    summary: CiGateSummary,
    payload: dict[str, Any],
    api_key: str | None,
) -> list[_JUnitCase]:
    raw_failures = payload.get("failures") if isinstance(payload, dict) else None
    cleaned_failures = (
        [_clean_text(item, api_key) for item in raw_failures]
        if isinstance(raw_failures, list)
        else []
    )
    used_indices: set[int] = set()

    def _match_failure(prefix: str) -> list[str]:
        if summary.passed:
            return []
        for idx, message in enumerate(cleaned_failures):
            if idx in used_indices:
                continue
            if message.startswith(prefix):
                used_indices.add(idx)
                return [message]
        return []

    cases: list[_JUnitCase] = []
    parity_kind = payload.get("kind") if isinstance(payload, dict) else None
    if parity_kind == "single":
        deltas = payload.get("deltas") if isinstance(payload, dict) else None
        if isinstance(deltas, list):
            for item in deltas:
                if not isinstance(item, dict):
                    continue
                metric = str(item.get("metric", "metric"))
                cases.append(
                    _JUnitCase(
                        name=_clean_text(f"metric {metric}", api_key),
                        failures=_match_failure(f"{metric}:"),
                    )
                )
    elif parity_kind == "ladder":
        steps = payload.get("steps") if isinstance(payload, dict) else None
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, dict):
                    continue
                concurrency = step.get("concurrency", "?")
                deltas = step.get("deltas")
                if isinstance(deltas, list) and deltas:
                    for delta in deltas:
                        if not isinstance(delta, dict):
                            continue
                        metric = str(delta.get("metric", "metric"))
                        cases.append(
                            _JUnitCase(
                                name=_clean_text(
                                    f"concurrency {concurrency} / {metric}",
                                    api_key,
                                ),
                                failures=_match_failure(
                                    f"concurrency {concurrency}: {metric}:"
                                ),
                            )
                        )
                else:
                    cases.append(
                        _JUnitCase(
                            name=_clean_text(f"concurrency {concurrency}", api_key),
                            failures=_match_failure(f"concurrency {concurrency}:"),
                        )
                    )
    return cases


def _calibration_cases(
    summary: CiGateSummary,
    payload: dict[str, Any],
    api_key: str | None,
) -> list[_JUnitCase]:
    after_parity = payload.get("after_parity") if isinstance(payload, dict) else None
    if not isinstance(after_parity, dict):
        return []
    merged_failures = list(summary.failures) if not summary.passed else []
    parity_payload = dict(after_parity)
    if not merged_failures and not summary.passed:
        raw_after_failures = after_parity.get("failures")
        if isinstance(raw_after_failures, list):
            merged_failures = [_clean_text(item, api_key) for item in raw_after_failures]
    parity_payload["failures"] = merged_failures
    cases = _parity_cases(summary, parity_payload, api_key)

    fit_set = set(
        payload.get("fit_concurrencies")
        if isinstance(payload.get("fit_concurrencies"), list)
        else []
    )
    holdout_set = set(
        payload.get("holdout_concurrencies")
        if isinstance(payload.get("holdout_concurrencies"), list)
        else []
    )
    if after_parity.get("kind") == "ladder" and (fit_set or holdout_set):
        annotated: list[_JUnitCase] = []
        for case in cases:
            name = case.name
            if name.startswith("concurrency "):
                head = name.split(" ", 1)[1].split(" /", 1)[0].strip()
                if head.isdigit():
                    conc = int(head)
                    role = (
                        "holdout"
                        if conc in holdout_set
                        else ("fit" if conc in fit_set else "")
                    )
                    if role:
                        name = f"{name} [{role}]"
            annotated.append(_JUnitCase(name=_clean_text(name, api_key), failures=case.failures))
        return annotated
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
    elif summary.kind == "calibration":
        records = _calibration_cases(summary, payload, api_key)
        prefix = "calibration check"
    elif summary.kind == "parity":
        records = _parity_cases(summary, payload, api_key)
        prefix = "parity check"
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
            summary_message = "; ".join(case.failures)
            failure = ET.SubElement(
                testcase,
                "failure",
                {"message": summary_message, "type": "failure"},
            )
            failure.text = "\n".join(case.failures)

    return _XML_DECLARATION + "\n" + ET.tostring(suite, encoding="unicode") + "\n"


def _append_compare_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    metrics = _compare_metrics_dict(payload) if isinstance(payload, dict) else None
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


def _append_parity_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    if not isinstance(payload, dict):
        return
    mode = str(payload.get("kind", "-"))
    measured_source = str(payload.get("measured_source", "-"))
    simulated_source = str(payload.get("simulated_source", "-"))
    cost_model = str(payload.get("cost_model_version", "-"))
    lines.extend(
        [
            "",
            f"- Mode: {_md_inline(mode, api_key)}",
            f"- Labels: MEASURED ({_md_inline(measured_source, api_key)}) "
            f"vs SIMULATED ({_md_inline(simulated_source, api_key)})",
            f"- Cost model: {_md_inline(cost_model, api_key)}",
        ]
    )
    provenance = payload.get("provenance")
    if isinstance(provenance, dict):
        model = str(provenance.get("model", "")).strip()
        if model:
            lines.append(f"- Model: {_md_inline(model, api_key)}")

    if mode == "ladder":
        measured_peak = payload.get("measured_peak_concurrency")
        simulated_peak = payload.get("simulated_peak_concurrency")
        measured_peak_text = "none" if measured_peak is None else str(measured_peak)
        simulated_peak_text = "none" if simulated_peak is None else str(simulated_peak)
        lines.append(
            "- Peak concurrency (measured / simulated): "
            f"{_md_inline(measured_peak_text, api_key)} / "
            f"{_md_inline(simulated_peak_text, api_key)}"
        )
        steps = payload.get("steps")
        lines.extend(
            [
                "",
                "## Concurrency Ladder",
                "",
                "| Concurrency | MEASURED tok/s | SIMULATED CB tok/s "
                "| MEASURED TTFT P95 (ms) | SIMULATED TTFT P95 (ms) "
                "| MEASURED TPOT P50 (ms) | SIMULATED TPOT P50 (ms) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        if not isinstance(steps, list) or not steps:
            lines.append("| - | - | - | - | - | - | - |")
            return
        for item in steps:
            if not isinstance(item, dict):
                continue
            raw_cb = item.get("simulated_cb")
            sim_cb = raw_cb if isinstance(raw_cb, dict) else None
            row = [
                _md_cell(item.get("concurrency", "-"), api_key),
                _md_cell(_format_optional(item.get("measured_tok_s")), api_key),
                _md_cell(
                    _format_optional(sim_cb.get("output_tokens_per_sec") if sim_cb else None),
                    api_key,
                ),
                _md_cell(_format_optional(item.get("measured_ttft_p95_ms")), api_key),
                _md_cell(
                    _format_optional(sim_cb.get("ttft_p95_ms") if sim_cb else None),
                    api_key,
                ),
                _md_cell(_format_optional(item.get("measured_tpot_p50_ms")), api_key),
                _md_cell(
                    _format_optional(sim_cb.get("tpot_p50_ms") if sim_cb else None),
                    api_key,
                ),
            ]
            lines.append("| " + " | ".join(row) + " |")
        return

    deltas = payload.get("deltas")
    lines.extend(
        [
            "",
            "## Deltas",
            "",
            "| Metric | MEASURED | SIMULATED | Abs Diff | Rel Error (%) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    if not isinstance(deltas, list) or not deltas:
        lines.append("| - | - | - | - | - |")
        return
    for item in deltas:
        if not isinstance(item, dict):
            continue
        row = [
            _md_cell(item.get("metric", "-"), api_key),
            _md_cell(_format_optional(item.get("measured")), api_key),
            _md_cell(_format_optional(item.get("simulated")), api_key),
            _md_cell(_format_optional(item.get("abs_diff")), api_key),
            _md_cell(_format_optional(item.get("rel_error_pct")), api_key),
        ]
        lines.append("| " + " | ".join(row) + " |")


def _append_calibration_markdown(
    lines: list[str],
    payload: dict[str, Any],
    api_key: str | None,
) -> None:
    if not isinstance(payload, dict):
        return
    measured_source = str(payload.get("measured_source", "-"))
    simulated_source = str(payload.get("simulated_source", "-"))
    base_profile = str(payload.get("base_profile", "-"))
    calibrated_id = str(payload.get("calibrated_profile_id", "-"))
    fit_concurrencies = payload.get("fit_concurrencies")
    holdout_concurrencies = payload.get("holdout_concurrencies")
    fit_text = (
        ",".join(str(item) for item in fit_concurrencies)
        if isinstance(fit_concurrencies, list) and fit_concurrencies
        else "-"
    )
    holdout_text = (
        ",".join(str(item) for item in holdout_concurrencies)
        if isinstance(holdout_concurrencies, list) and holdout_concurrencies
        else "none"
    )
    lines.extend(
        [
            "",
            f"- Labels: MEASURED ({_md_inline(measured_source, api_key)}) "
            f"vs SIMULATED ({_md_inline(simulated_source, api_key)})",
            f"- Profiles: {_md_inline(base_profile, api_key)} -> "
            f"{_md_inline(calibrated_id, api_key)}",
            f"- Fit concurrencies: {_md_inline(fit_text, api_key)}",
            f"- Holdout concurrencies: {_md_inline(holdout_text, api_key)}",
            f"- Evaluations: {_md_inline(_format_scalar(payload.get('evaluations')), api_key)}",
        ]
    )

    before_score = payload.get("before_score")
    after_score = payload.get("after_score")
    before_dict = before_score if isinstance(before_score, dict) else {}
    after_dict = after_score if isinstance(after_score, dict) else {}
    lines.extend(
        [
            "",
            "## Score Convergence",
            "",
            "| Metric | Before (%) | After (%) | Delta (%) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key in ("fit_mape_pct", "holdout_mape_pct", "max_abs_err_pct"):
        b_val = before_dict.get(key)
        a_val = after_dict.get(key)
        delta_val: float | None = None
        if (
            not isinstance(b_val, bool)
            and not isinstance(a_val, bool)
            and isinstance(b_val, int | float)
            and isinstance(a_val, int | float)
            and math.isfinite(float(b_val))
            and math.isfinite(float(a_val))
        ):
            delta_val = float(a_val) - float(b_val)
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(key, api_key),
                    _md_cell(_format_optional(b_val), api_key),
                    _md_cell(_format_optional(a_val), api_key),
                    _md_cell(f"{delta_val:+.2f}" if delta_val is not None else "-", api_key),
                ]
            )
            + " |"
        )

    changes = payload.get("param_changes")
    lines.extend(
        [
            "",
            "## Parameter Changes",
            "",
            "| Parameter | Before | After | Rel Change (%) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    if not isinstance(changes, list) or not changes:
        lines.append("| - | - | - | - |")
        return
    for item in changes:
        if not isinstance(item, dict):
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(item.get("name", "-"), api_key),
                    _md_cell(_format_optional(item.get("before"), digits=4), api_key),
                    _md_cell(_format_optional(item.get("after"), digits=4), api_key),
                    _md_cell(_format_optional(item.get("rel_change_pct"), digits=2), api_key),
                ]
            )
            + " |"
        )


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
    elif summary.kind == "calibration":
        _append_calibration_markdown(lines, payload, api_key)
    elif summary.kind == "parity":
        _append_parity_markdown(lines, payload, api_key)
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
