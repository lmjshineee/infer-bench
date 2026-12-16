#!/usr/bin/env python3
"""End-to-end adversarial red-team audit script for infer-bench V4/V5/V6C."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from infer_bench.ci_gate import export_ci_gate
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import (
    BenchmarkReport,
    CiGateSummary,
    LatencyStats,
    MockConfig,
    SweepReport,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_CHECK_FAILED = 2
SUBPROCESS_TIMEOUT_S = 30.0
REDTEAM_SECRET = "sk-v6c-redteam-secret-5f7a9c"

_MOCK_CONFIG = MockConfig(
    host="127.0.0.1",
    port=0,
    ttft_ms=8.0,
    itl_ms=0.5,
    default_output_tokens=1,
    prefix_len=0,
)


@dataclass(slots=True)
class _ProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


class _UsageError(Exception):
    """Argument parsing error mapped to exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _safe_detail(value: object, limit: int = 300) -> str:
    text = str(value).replace(REDTEAM_SECRET, "***")
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _check_result(name: str, failures: list[str]) -> dict[str, Any]:
    return {"name": name, "passed": not failures, "failures": failures}


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: Any) -> Path:
    return _write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


async def _run_cli(args: list[str], *, timeout_s: float = SUBPROCESS_TIMEOUT_S) -> _ProcessResult:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "infer_bench.cli",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout_s):
            stdout_raw, stderr_raw = await process.communicate()
    except TimeoutError:
        process.kill()
        await process.wait()
        return _ProcessResult(None, "", "", True)
    return _ProcessResult(
        process.returncode,
        stdout_raw.decode("utf-8", errors="replace"),
        stderr_raw.decode("utf-8", errors="replace"),
        False,
    )


def _write_scenario(path: Path, *, name: str, extra_line: str | None = None) -> Path:
    lines = [
        f"name: {json.dumps(name)}",
        "model: mock-llm",
        "num_requests: 2",
        "max_concurrency: 1",
        "prompt_chars: 64",
        "shared_prefix_ratio: 0.0",
        "max_tokens: 1",
        "timeout_s: 5.0",
        "seed: 42",
    ]
    if extra_line is not None:
        lines.append(extra_line)
    return _write_text(path, "\n".join(lines) + "\n")


def _write_baseline(path: Path) -> Path:
    zero_stats = LatencyStats(
        count=2,
        mean=0.0,
        p50=0.0,
        p95=0.0,
        p99=0.0,
        min=0.0,
        max=0.0,
    )
    report = BenchmarkReport(
        scenario="v6c-baseline",
        target_url="http://127.0.0.1:1",
        total_requests=2,
        completed_requests=2,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.02,
        rps=100.0,
        output_tokens_per_sec=100.0,
        ttft_ms=zero_stats,
        itl_ms=zero_stats,
        e2e_ms=zero_stats,
        errors={},
    )
    return _write_json(path, report.to_dict())


def _write_suite_config(
    path: Path,
    *,
    name: str,
    target: str,
    cases: list[tuple[str, str | Path, str | Path | None]],
    rules: list[str] | None = None,
    extra_top: list[str] | None = None,
) -> Path:
    lines = [
        f"name: {json.dumps(name)}",
        f"target: {json.dumps(target)}",
        "engines: [python]",
        "rounds: 1",
        "warmup_rounds: 0",
    ]
    if rules:
        lines.append("rules:")
        lines.extend(f"  {line}" for line in rules)
    if extra_top:
        lines.extend(extra_top)
    lines.append("cases:")
    for case_name, scenario_path, baseline_path in cases:
        lines.append(f"  - name: {json.dumps(case_name)}")
        lines.append(f"    scenario: {json.dumps(str(scenario_path))}")
        if baseline_path is not None:
            lines.append(f"    baseline: {json.dumps(str(baseline_path))}")
    return _write_text(path, "\n".join(lines) + "\n")


def _audit_exit(
    failures: list[str],
    label: str,
    process: _ProcessResult,
    expected_code: int,
) -> None:
    if process.timed_out:
        failures.append(f"{label}: timed out after {SUBPROCESS_TIMEOUT_S:.0f}s")
    elif process.returncode != expected_code:
        failures.append(
            f"{label}: exit code {process.returncode}, expected {expected_code}"
        )


def _audit_secret_absence(
    failures: list[str],
    label: str,
    process: _ProcessResult,
    artifact_paths: list[Path],
) -> None:
    for stream_name, content in (("stdout", process.stdout), ("stderr", process.stderr)):
        if REDTEAM_SECRET in content:
            failures.append(f"{label}: secret leaked in {stream_name}")
    for path in artifact_paths:
        if not path.is_file():
            failures.append(f"{label}: expected artifact missing ({path.name})")
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            failures.append(f"{label}: cannot read {path.name}: {_safe_detail(exc)}")
            continue
        if REDTEAM_SECRET in content:
            failures.append(f"{label}: secret leaked in {path.name}")


def _audit_usage_error(
    failures: list[str],
    label: str,
    process: _ProcessResult,
) -> None:
    if process.timed_out:
        failures.append(f"{label}: timed out after {SUBPROCESS_TIMEOUT_S:.0f}s")
        return
    if process.returncode != EXIT_RUNTIME_ERROR:
        failures.append(
            f"{label}: exit code {process.returncode}, expected {EXIT_RUNTIME_ERROR}"
        )
    if "Traceback" in process.stdout or "Traceback" in process.stderr:
        failures.append(f"{label}: emitted Traceback")
    if not process.stderr.strip():
        failures.append(f"{label}: stderr was empty")
    if REDTEAM_SECRET in process.stdout:
        failures.append(f"{label}: secret leaked in stdout")
    if REDTEAM_SECRET in process.stderr:
        failures.append(f"{label}: secret leaked in stderr")


async def _check_secret_leak_audit(base_url: str, root: Path) -> dict[str, Any]:
    failures: list[str] = []
    work = root / "secret_leak_audit"
    work.mkdir(parents=True, exist_ok=True)
    secret = REDTEAM_SECRET
    scenario = _write_scenario(work / "scenario.yaml", name=f"scenario-{secret}")
    baseline = _write_baseline(work / "baseline.json")
    suite_config = _write_suite_config(
        work / "suite.yaml",
        name=f"suite-{secret}",
        target=base_url,
        cases=[(f"case-{secret}", scenario, baseline)],
        rules=["max_ttft_p95_pct: 0"],
    )
    suite_out = work / "suite-out"
    suite_proc = await _run_cli(
        [
            "suite",
            "--config",
            str(suite_config),
            "--out-dir",
            str(suite_out),
            "--api-key",
            secret,
        ]
    )
    _audit_exit(failures, "suite failure exit", suite_proc, EXIT_CHECK_FAILED)
    _audit_secret_absence(
        failures,
        "suite artifacts",
        suite_proc,
        [suite_out / "summary.json", suite_out / "report.md"],
    )
    suite_summary = suite_out / "summary.json"
    if suite_summary.is_file():
        try:
            suite_payload = json.loads(suite_summary.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"suite failure exit: invalid summary.json: {_safe_detail(exc)}")
        else:
            if not isinstance(suite_payload, dict) or suite_payload.get("passed") is not False:
                failures.append("suite failure exit: report did not record a failed suite")

    sweep_out = work / "sweep-out"
    sweep_proc = await _run_cli(
        [
            "sweep",
            "--scenario",
            str(_write_scenario(work / "sweep_scenario.yaml", name=f"sweep-{secret}")),
            "--target",
            base_url,
            "--concurrencies",
            "1,2",
            "--out-dir",
            str(sweep_out),
            "--api-key",
            secret,
            "--max-ttft-p95-ms",
            "0.0",
        ]
    )
    _audit_exit(failures, "sweep failure exit", sweep_proc, EXIT_CHECK_FAILED)
    _audit_secret_absence(
        failures,
        "sweep artifacts",
        sweep_proc,
        [sweep_out / "summary.json", sweep_out / "report.md"],
    )
    sweep_summary = sweep_out / "summary.json"
    if sweep_summary.is_file():
        try:
            sweep_payload = json.loads(sweep_summary.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"sweep failure exit: invalid summary.json: {_safe_detail(exc)}")
        else:
            if (
                not isinstance(sweep_payload, dict)
                or sweep_payload.get("max_safe_concurrency") is not None
            ):
                failures.append("sweep failure exit: report did not record zero safe concurrency")

    suite_usage = await _run_cli(
        [
            "suite",
            "--config",
            str(suite_config),
            "--out-dir",
            str(work / "suite-usage-out"),
            "--api-key",
            secret,
            secret,
        ]
    )
    _audit_usage_error(failures, "suite usage error", suite_usage)

    sweep_usage = await _run_cli(
        [
            "sweep",
            "--scenario",
            str(work / "sweep_scenario.yaml"),
            "--target",
            base_url,
            "--concurrencies",
            "1",
            "--out-dir",
            str(work / "sweep-usage-out"),
            "--api-key",
            secret,
            secret,
        ]
    )
    _audit_usage_error(failures, "sweep usage error", sweep_usage)
    return _check_result("secret_leak_audit", failures)


async def _check_malicious_config_rejection(root: Path) -> dict[str, Any]:
    failures: list[str] = []
    work = root / "malicious_config_rejection"
    work.mkdir(parents=True, exist_ok=True)
    target = "http://127.0.0.1:1"

    valid_scenario = _write_scenario(work / "valid_scenario.yaml", name="valid-scenario")
    unknown_scenario = _write_scenario(
        work / "unknown_scenario.yaml",
        name="unknown-scenario",
        extra_line="unexpected_setting: true",
    )
    missing_path = work / "absent"

    unknown_suite = _write_suite_config(
        work / "unknown_suite.yaml",
        name="malicious-suite",
        target=target,
        cases=[("case", valid_scenario, None)],
        extra_top=["unexpected_top_level: true"],
    )
    missing_scenario_suite = _write_suite_config(
        work / "missing_scenario_suite.yaml",
        name="missing-scenario-suite",
        target=target,
        cases=[("case", missing_path / "scenario.yaml", None)],
    )

    def suite_rule_config(label: str, rule_line: str) -> Path:
        return _write_suite_config(
            work / f"{label}.yaml",
            name=label,
            target=target,
            cases=[("case", valid_scenario, None)],
            rules=[rule_line],
        )

    cases: list[tuple[str, list[str]]] = [
        (
            "suite_unknown_field",
            [
                "suite",
                "--config",
                str(unknown_suite),
                "--out-dir",
                str(work / "out-suite-unknown"),
            ],
        ),
        (
            "sweep_unknown_scenario_field",
            [
                "sweep",
                "--scenario",
                str(unknown_scenario),
                "--target",
                target,
                "--concurrencies",
                "1",
                "--out-dir",
                str(work / "out-sweep-unknown"),
            ],
        ),
        (
            "suite_missing_config",
            [
                "suite",
                "--config",
                str(missing_path / "suite.yaml"),
                "--out-dir",
                str(work / "out-suite-missing-config"),
            ],
        ),
        (
            "suite_missing_scenario",
            [
                "suite",
                "--config",
                str(missing_scenario_suite),
                "--out-dir",
                str(work / "out-suite-missing-scenario"),
            ],
        ),
        (
            "sweep_missing_scenario",
            [
                "sweep",
                "--scenario",
                str(missing_path / "scenario.yaml"),
                "--target",
                target,
                "--concurrencies",
                "1",
                "--out-dir",
                str(work / "out-sweep-missing-scenario"),
            ],
        ),
        (
            "suite_negative_slo",
            [
                "suite",
                "--config",
                str(suite_rule_config("suite_negative", "max_error_rate: -0.1")),
                "--out-dir",
                str(work / "out-suite-negative"),
            ],
        ),
        (
            "suite_nan_slo",
            [
                "suite",
                "--config",
                str(suite_rule_config("suite_nan", "max_error_rate: .nan")),
                "--out-dir",
                str(work / "out-suite-nan"),
            ],
        ),
        (
            "suite_inf_slo",
            [
                "suite",
                "--config",
                str(suite_rule_config("suite_inf", "max_ttft_p95_pct: .inf")),
                "--out-dir",
                str(work / "out-suite-inf"),
            ],
        ),
        (
            "sweep_negative_slo",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "1",
                "--out-dir",
                str(work / "out-sweep-negative"),
                "--max-ttft-p95-ms",
                "-1",
            ],
        ),
        (
            "sweep_nan_slo",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "1",
                "--out-dir",
                str(work / "out-sweep-nan"),
                "--max-error-rate",
                "nan",
            ],
        ),
        (
            "sweep_inf_slo",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "1",
                "--out-dir",
                str(work / "out-sweep-inf"),
                "--max-itl-p95-ms",
                "inf",
            ],
        ),
        (
            "sweep_zero_concurrency",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "0,2",
                "--out-dir",
                str(work / "out-sweep-zero"),
            ],
        ),
        (
            "sweep_duplicate_concurrency",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "1,1",
                "--out-dir",
                str(work / "out-sweep-duplicate"),
            ],
        ),
        (
            "sweep_fractional_concurrency",
            [
                "sweep",
                "--scenario",
                str(valid_scenario),
                "--target",
                target,
                "--concurrencies",
                "1.5",
                "--out-dir",
                str(work / "out-sweep-fractional"),
            ],
        ),
    ]

    for label, argv in cases:
        process = await _run_cli(argv)
        if process.timed_out:
            failures.append(f"{label}: timed out after {SUBPROCESS_TIMEOUT_S:.0f}s")
            continue
        if process.returncode != EXIT_RUNTIME_ERROR:
            failures.append(
                f"{label}: exit code {process.returncode}, expected {EXIT_RUNTIME_ERROR}"
            )
        if "Traceback" in process.stdout or "Traceback" in process.stderr:
            failures.append(f"{label}: emitted Traceback")
        stderr_lines = process.stderr.strip().splitlines()
        if len(stderr_lines) != 1:
            failures.append(
                f"{label}: stderr must be one line, got {len(stderr_lines)}"
            )
    return _check_result("malicious_config_rejection", failures)


async def _check_sweep_stop(base_url: str, root: Path) -> dict[str, Any]:
    failures: list[str] = []
    work = root / "sweep_stop_and_no_safe_contract"
    work.mkdir(parents=True, exist_ok=True)
    scenario_path = work / "scenario.yaml"
    scenario_bytes = (
        "\n".join(
            [
                "# deterministic v6c sweep stop contract",
                "name: sweep-stop-contract",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 1",
                "prompt_chars: 64",
                "shared_prefix_ratio: 0.0",
                "max_tokens: 1",
                "timeout_s: 5.0",
                "seed: 42",
                "extra_headers:",
                "  X-Redteam: stop-contract",
            ]
        )
        + "\n"
    ).encode()
    scenario_path.write_bytes(scenario_bytes)
    out_dir = work / "out"
    process = await _run_cli(
        [
            "sweep",
            "--scenario",
            str(scenario_path),
            "--target",
            base_url,
            "--concurrencies",
            "1,2,4",
            "--out-dir",
            str(out_dir),
            "--max-ttft-p95-ms",
            "0.0",
            "--stop-on-violation",
        ]
    )
    _audit_exit(failures, "sweep stop", process, EXIT_CHECK_FAILED)

    summary_path = out_dir / "summary.json"
    if not summary_path.is_file():
        failures.append("sweep stop: summary.json was not written")
    else:
        try:
            raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            report = SweepReport.from_dict(raw_summary)
        except (
            OSError,
            json.JSONDecodeError,
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            failures.append(f"sweep stop: invalid summary.json: {_safe_detail(exc)}")
        else:
            if report.stopped_early is not True:
                failures.append("sweep stop: stopped_early was not true")
            if report.max_safe_concurrency is not None:
                failures.append("sweep stop: max_safe_concurrency was not null")
            if [step.concurrency for step in report.steps] != [1]:
                failures.append(
                    "sweep stop: expected only concurrency 1 to execute, got "
                    f"{[step.concurrency for step in report.steps]}"
                )
            if not report.steps or report.steps[0].passed or report.steps[0].report is None:
                failures.append("sweep stop: first step did not record an evaluated SLO violation")

    if (out_dir / "steps" / "c2.json").exists() or (out_dir / "steps" / "c4.json").exists():
        failures.append("sweep stop: later concurrency step artifacts were written")
    if not (out_dir / "steps" / "c1.json").is_file():
        failures.append("sweep stop: first concurrency step artifact was not written")
    if scenario_path.read_bytes() != scenario_bytes:
        failures.append("sweep stop: original scenario YAML bytes changed")
    return _check_result("sweep_stop_and_no_safe_contract", failures)


def _audit_ci_gate_outputs(
    *,
    label: str,
    summary_path: Path,
    expected_kind: str,
    expected_total: int,
    expected_failed: int,
    expected_passed: bool,
    output_dir: Path,
    failures: list[str],
) -> None:
    if not summary_path.is_file():
        failures.append(f"{label}: summary.json was not written")
        return
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"{label}: invalid summary.json: {_safe_detail(exc)}")
        return
    if not isinstance(payload, dict):
        failures.append(f"{label}: summary.json is not a JSON object")
        return

    if expected_kind == "suite":
        results = payload.get("results")
        if not isinstance(results, list):
            failures.append(f"{label}: suite summary is missing results")
            return
        source_total = len(results)
        source_failed = sum(
            1 for item in results if isinstance(item, dict) and item.get("passed") is False
        )
        source_passed = payload.get("passed") is True
    else:
        steps = payload.get("steps")
        if not isinstance(steps, list):
            failures.append(f"{label}: sweep summary is missing steps")
            return
        source_total = len(steps)
        source_failed = sum(
            1 for item in steps if isinstance(item, dict) and item.get("passed") is False
        )
        source_passed = payload.get("max_safe_concurrency") is not None

    if (source_total, source_failed, source_passed) != (
        expected_total,
        expected_failed,
        expected_passed,
    ):
        failures.append(
            f"{label}: unexpected source counts "
            f"({source_total}, {source_failed}, {source_passed}), expected "
            f"({expected_total}, {expected_failed}, {expected_passed})"
        )

    junit_path = output_dir / "nested" / "junit.xml"
    markdown_path = output_dir / "nested" / "summary.md"
    try:
        gate_summary = export_ci_gate(
            summary_path,
            junit_out=junit_path,
            markdown_out=markdown_path,
            api_key=REDTEAM_SECRET,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        failures.append(f"{label}: export_ci_gate raised: {_safe_detail(exc)}")
        return

    if not isinstance(gate_summary, CiGateSummary):
        failures.append(f"{label}: export_ci_gate returned an invalid summary type")
        return
    if gate_summary.kind != expected_kind:
        failures.append(
            f"{label}: kind is {gate_summary.kind!r}, expected {expected_kind!r}"
        )
    if gate_summary.total_checks != source_total:
        failures.append(
            f"{label}: total_checks={gate_summary.total_checks}, expected {source_total}"
        )
    if gate_summary.failed_checks != source_failed:
        failures.append(
            f"{label}: failed_checks={gate_summary.failed_checks}, expected {source_failed}"
        )
    if gate_summary.passed is not source_passed:
        failures.append(
            f"{label}: passed={gate_summary.passed}, expected {source_passed}"
        )
    if gate_summary.junit_xml_path != str(junit_path):
        failures.append(f"{label}: junit_xml_path was not populated")
    if gate_summary.markdown_path != str(markdown_path):
        failures.append(f"{label}: markdown_path was not populated")
    if REDTEAM_SECRET in json.dumps(gate_summary.to_dict()):
        failures.append(f"{label}: secret leaked in CiGateSummary")

    if not junit_path.is_file() or not markdown_path.is_file():
        failures.append(f"{label}: expected JUnit or Markdown output was missing")
        return
    try:
        xml_text = junit_path.read_text(encoding="utf-8")
        markdown_text = markdown_path.read_text(encoding="utf-8")
    except OSError as exc:
        failures.append(f"{label}: cannot read gate output: {_safe_detail(exc)}")
        return
    if REDTEAM_SECRET in xml_text:
        failures.append(f"{label}: secret leaked in JUnit XML")
    if REDTEAM_SECRET in markdown_text:
        failures.append(f"{label}: secret leaked in Markdown")

    try:
        root_element = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        failures.append(f"{label}: JUnit XML is not strictly parseable: {_safe_detail(exc)}")
    else:
        if root_element.tag not in ("testsuite", "testsuites"):
            failures.append(f"{label}: unexpected JUnit root element {root_element.tag!r}")
        testcases = root_element.findall(".//testcase")
        failure_nodes = root_element.findall(".//failure")
        if len(testcases) < 1:
            failures.append(f"{label}: JUnit XML contains no testcase")
        if len(failure_nodes) != gate_summary.failed_checks:
            failures.append(
                f"{label}: JUnit failure count {len(failure_nodes)} != "
                f"failed_checks {gate_summary.failed_checks}"
            )
        if root_element.tag == "testsuite":
            if root_element.attrib.get("tests") != str(len(testcases)):
                failures.append(f"{label}: testsuite tests attribute is inaccurate")
            if root_element.attrib.get("failures") != str(gate_summary.failed_checks):
                failures.append(f"{label}: testsuite failures attribute is inaccurate")

    badge = "PASS" if gate_summary.passed else "FAIL"
    if badge not in markdown_text:
        failures.append(f"{label}: Markdown is missing {badge} status badge")
    if "|" not in markdown_text:
        failures.append(f"{label}: Markdown is missing a metrics table")


async def _check_ci_gate_roundtrip(base_url: str, root: Path) -> dict[str, Any]:
    failures: list[str] = []
    work = root / "ci_gate_roundtrip_audit"
    work.mkdir(parents=True, exist_ok=True)
    secret = REDTEAM_SECRET

    suite_work = work / "suite"
    case_scenario = _write_scenario(
        suite_work / "scenario.yaml", name=f"scenario-{secret}"
    )
    baseline = _write_baseline(suite_work / "baseline.json")
    suite_config = _write_suite_config(
        suite_work / "suite.yaml",
        name=f"suite-{secret}",
        target=base_url,
        cases=[
            (f"pass-case-{secret}", case_scenario, None),
            (f"fail-case-{secret}", case_scenario, baseline),
        ],
        rules=["max_ttft_p95_pct: 0"],
    )
    suite_out = suite_work / "out"
    suite_proc = await _run_cli(
        [
            "suite",
            "--config",
            str(suite_config),
            "--out-dir",
            str(suite_out),
        ]
    )
    _audit_exit(failures, "ci_gate suite source", suite_proc, EXIT_CHECK_FAILED)
    _audit_ci_gate_outputs(
        label="ci_gate suite",
        summary_path=suite_out / "summary.json",
        expected_kind="suite",
        expected_total=2,
        expected_failed=1,
        expected_passed=False,
        output_dir=work / "suite_gate",
        failures=failures,
    )

    sweep_work = work / "sweep"
    sweep_scenario = _write_scenario(
        sweep_work / "scenario.yaml", name=f"sweep-{secret}"
    )
    sweep_out = sweep_work / "out"
    sweep_proc = await _run_cli(
        [
            "sweep",
            "--scenario",
            str(sweep_scenario),
            "--target",
            base_url,
            "--concurrencies",
            "1,2",
            "--out-dir",
            str(sweep_out),
            "--max-ttft-p95-ms",
            "0.0",
        ]
    )
    _audit_exit(failures, "ci_gate sweep source", sweep_proc, EXIT_CHECK_FAILED)
    _audit_ci_gate_outputs(
        label="ci_gate sweep",
        summary_path=sweep_out / "summary.json",
        expected_kind="sweep",
        expected_total=2,
        expected_failed=2,
        expected_passed=False,
        output_dir=work / "sweep_gate",
        failures=failures,
    )
    return _check_result("ci_gate_roundtrip_audit", failures)


async def _run_checks() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="v6-e2e-redteam-") as temp_dir:
        root = Path(temp_dir)
        async with MockSSEServer(_MOCK_CONFIG) as server:
            checks.append(await _check_secret_leak_audit(server.base_url, root))
            checks.append(await _check_malicious_config_rejection(root))
            checks.append(await _check_sweep_stop(server.base_url, root))
            checks.append(await _check_ci_gate_roundtrip(server.base_url, root))
    return {"passed": all(item["passed"] for item in checks), "checks": checks}


def _print_checks(payload: dict[str, Any], *, json_out: Path | None = None) -> None:
    print("V6C End-to-End Red-Team Audit")
    print("=" * 36)
    for check in payload["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}  {check['name']}")
        for failure in check["failures"]:
            print(f"  - {failure}")
    passed_count = sum(1 for check in payload["checks"] if check["passed"])
    print()
    print(
        f"Overall: {'PASS' if payload['passed'] else 'FAIL'} "
        f"({passed_count}/{len(payload['checks'])} checks)"
    )
    if json_out is not None:
        print(f"result written to: {json_out}")


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="v6_e2e_redteam.py",
        description="Run deterministic V6C end-to-end adversarial audits.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path to write the JSON result object",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        parser.print_usage(sys.stderr)
        print(f"v6-e2e-redteam: error: {_safe_detail(exc)}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    try:
        payload = asyncio.run(_run_checks())
        if args.json_out is not None:
            _write_json(args.json_out, payload)
    except Exception as exc:
        print(f"v6-e2e-redteam: error: {_safe_detail(exc)}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    _print_checks(payload, json_out=args.json_out)
    return EXIT_OK if payload["passed"] else EXIT_CHECK_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
