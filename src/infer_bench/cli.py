"""CLI entrypoint for infer-bench (T03 + V2B + V4 + V5 + V6).

Implements the subcommands from SPEC §4, §7, §9, §10 & §11
(``engines`` / ``mock`` / ``run`` / ``compare`` / ``suite`` / ``sweep`` / ``report`` / ``ci-gate``).

Exit-code contract:

* ``0`` -- success, or ``compare`` found no SLO regression.
* ``1`` -- runtime/usage problem: bad arguments, missing file, invalid JSON or an invalid
  report field. These are always reported as a one-line message on stderr, never as an
  uncaught traceback.
* ``2`` -- ``compare`` only: at least one SLO gate regressed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import sys
from pathlib import Path
from typing import NoReturn

import yaml

from infer_bench.ci_gate import export_ci_gate, render_github_summary
from infer_bench.compare import (
    ERROR_RATE_KEY,
    ITL_P95_KEY,
    THROUGHPUT_KEY,
    TTFT_P95_KEY,
    compare_reports,
)
from infer_bench.dashboard import write_dashboard_html
from infer_bench.engines import (
    MOCK_ENGINE_CHOICES,
    RUN_ENGINE_CHOICES,
    EngineExecutionError,
    EngineUnavailableError,
    discover_engines,
    resolve_engine,
    run_with_engine,
    serve_mock_subprocess,
)
from infer_bench.mock_server import MockSSEServer
from infer_bench.scenario import load_scenario
from infer_bench.schemas import (
    BenchmarkReport,
    CompareResult,
    CompareRules,
    LatencyStats,
    MockConfig,
    SweepSloRules,
)
from infer_bench.suite import load_suite, render_suite_markdown, run_suite
from infer_bench.sweep import parse_concurrencies, render_sweep_markdown, run_sweep

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_SLO_REGRESSION = 2

_RULE_WIDTH = 62


class CLIUsageError(Exception):
    """An argparse-level usage problem, mapped to exit code 1 instead of argparse's 2."""


class _ArgumentParser(argparse.ArgumentParser):
    """Parser whose ``error()`` raises instead of calling ``sys.exit(2)``.

    SPEC §4 fixes exit code ``1`` for parameter errors, so main() must be able to convert
    a usage problem into a return value rather than let argparse terminate the process.
    ``--help`` still exits with ``0`` through the stock ``parser.exit()`` path.
    """

    def error(self, message: str) -> NoReturn:
        raise CLIUsageError(message)


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    """Build the ``infer-bench`` argument parser (SPEC §4 contract)."""
    parser = _ArgumentParser(
        prog="infer-bench",
        description="Load-test an OpenAI-compatible streaming endpoint and gate SLO regressions.",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{engines,mock,run,compare,suite,sweep,report,ci-gate}",
    )

    engines = subparsers.add_parser(
        "engines",
        help="inspect available benchmark and mock engines",
        description="List supported engines and their availability.",
    )
    engines.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print engine availability as JSON",
    )

    mock = subparsers.add_parser(
        "mock", help="start the deterministic local mock SSE server", description="Mock server."
    )
    mock.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    mock.add_argument("--port", type=int, default=8080, help="bind port (default: 8080)")
    mock.add_argument("--ttft-ms", type=float, default=80.0, help="simulated TTFT (default: 80)")
    mock.add_argument("--itl-ms", type=float, default=20.0, help="simulated ITL (default: 20)")
    mock.add_argument(
        "--output-tokens", type=int, default=8, help="default tokens per response (default: 8)"
    )
    mock.add_argument(
        "--prefix-factor",
        type=float,
        default=0.25,
        help="TTFT multiplier on a prefix-cache hit (default: 0.25)",
    )
    mock.add_argument(
        "--fail-rate", type=float, default=0.0, help="injected HTTP failure rate (default: 0.0)"
    )
    mock.add_argument(
        "--disconnect-after-tokens",
        type=int,
        default=None,
        help="drop the stream after N tokens (default: off)",
    )
    mock.add_argument(
        "--engine",
        choices=MOCK_ENGINE_CHOICES,
        default="python",
        help="mock server engine (default: python)",
    )
    mock.add_argument(
        "--engine-bin",
        default=None,
        help="explicit path to a native mock engine binary",
    )

    run = subparsers.add_parser("run", help="run a load test from a YAML scenario")
    run.add_argument("--scenario", required=True, help="path to the scenario YAML file")
    run.add_argument("--target", required=True, help="base URL of the target server")
    run.add_argument("--out", required=True, help="path of the JSON report to write")
    run.add_argument("--api-key", default=None, help="bearer token sent to the target")
    run.add_argument(
        "--engine",
        choices=RUN_ENGINE_CHOICES,
        default="python",
        help="benchmark engine (default: python)",
    )
    run.add_argument(
        "--engine-bin",
        default=None,
        help="explicit path to a native run engine binary",
    )

    compare = subparsers.add_parser("compare", help="gate a candidate report against a baseline")
    compare.add_argument("baseline", help="baseline report JSON")
    compare.add_argument("candidate", help="candidate report JSON")
    compare.add_argument(
        "--max-ttft-p95-pct",
        type=float,
        default=15.0,
        help="allowed TTFT P95 increase in percent (default: 15)",
    )
    compare.add_argument(
        "--max-itl-p95-pct",
        type=float,
        default=15.0,
        help="allowed ITL P95 increase in percent (default: 15)",
    )
    compare.add_argument(
        "--max-throughput-drop-pct",
        type=float,
        default=10.0,
        help="allowed output throughput drop in percent (default: 10)",
    )
    compare.add_argument(
        "--max-error-rate",
        type=float,
        default=0.01,
        help="allowed candidate error rate ratio (default: 0.01)",
    )

    suite = subparsers.add_parser(
        "suite",
        help="run a multi-engine, multi-round benchmark matrix",
        description="Run a YAML-configured benchmark suite and write JSON/Markdown reports.",
    )
    suite.add_argument("--config", required=True, help="path to the suite YAML file")
    suite.add_argument("--out-dir", required=True, help="directory for suite artifacts")
    suite.add_argument(
        "--target",
        default=None,
        help="base URL override for all cases (defaults to suite YAML target)",
    )
    suite.add_argument("--api-key", default=None, help="bearer token sent to the target")

    sweep = subparsers.add_parser(
        "sweep",
        help="run a concurrency ladder sweep and find the SLO capacity knee",
        description="Run each concurrency step, evaluate absolute SLO limits, and "
        "write JSON/Markdown capacity reports.",
    )
    sweep.add_argument("--scenario", required=True, help="path to the scenario YAML file")
    sweep.add_argument("--target", required=True, help="base URL of the target server")
    sweep.add_argument(
        "--concurrencies",
        required=True,
        help="comma-separated positive concurrency steps (for example: 1,2,4,8)",
    )
    sweep.add_argument("--out-dir", required=True, help="directory for sweep artifacts")
    sweep.add_argument(
        "--engine",
        choices=RUN_ENGINE_CHOICES,
        default="python",
        help="benchmark engine (default: python)",
    )
    sweep.add_argument(
        "--engine-bin",
        default=None,
        help="explicit path to a native run engine binary",
    )
    sweep.add_argument("--api-key", default=None, help="bearer token sent to the target")
    sweep.add_argument(
        "--max-ttft-p95-ms",
        type=float,
        default=None,
        help="absolute TTFT P95 upper bound in milliseconds",
    )
    sweep.add_argument(
        "--max-itl-p95-ms",
        type=float,
        default=None,
        help="absolute ITL P95 upper bound in milliseconds",
    )
    sweep.add_argument(
        "--max-e2e-p95-ms",
        type=float,
        default=None,
        help="absolute E2E P95 upper bound in milliseconds",
    )
    sweep.add_argument(
        "--max-error-rate",
        type=float,
        default=0.01,
        help="absolute error rate upper bound (default: 0.01)",
    )
    sweep.add_argument(
        "--stop-on-violation",
        action="store_true",
        help="stop after the first failing step when higher steps remain",
    )

    report = subparsers.add_parser(
        "report",
        help="render an offline HTML/SVG dashboard from a run, suite, or sweep JSON report",
        description="Generate a zero-dependency standalone HTML5 + inline SVG report.",
    )
    report.add_argument("--input", required=True, help="path to run/suite/sweep JSON report")
    report.add_argument("--out", required=True, help="output path for standalone HTML report")
    report.add_argument("--title", default=None, help="optional custom page title")
    report.add_argument(
        "--api-key",
        default=None,
        help="optional secret value to redact from rendered HTML",
    )

    ci_gate = subparsers.add_parser(
        "ci-gate",
        help="export JUnit XML and GitHub Actions summary from compare, suite, or sweep JSON",
        description="Evaluate a report JSON artifact and export CI gate outputs.",
    )
    ci_gate.add_argument("--input", required=True, help="path to compare/suite/sweep JSON report")
    ci_gate.add_argument("--junit-out", default=None, help="optional output path for JUnit XML")
    ci_gate.add_argument(
        "--markdown-out",
        default=None,
        help="optional output path for GitHub Actions Markdown summary",
    )
    ci_gate.add_argument(
        "--api-key",
        default=None,
        help="optional secret value to redact from all CI gate outputs",
    )
    ci_gate.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print CiGateSummary as JSON to stdout instead of Markdown",
    )
    return parser


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Run one CLI invocation and return its exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except CLIUsageError as exc:
        effective_argv = sys.argv[1:] if argv is None else argv
        secret = _extract_api_key(effective_argv)
        if effective_argv and effective_argv[0] == "suite":
            return _fail(_redact_api_key(str(exc), secret))
        if effective_argv and effective_argv[0] in ("sweep", "report", "ci-gate"):
            return _fail(_redact_api_key(_single_line(str(exc)), secret))
        parser.print_usage(sys.stderr)
        return _fail(_redact_api_key(str(exc), secret))

    if args.command == "engines":
        return _cmd_engines(args)
    if args.command == "mock":
        return _cmd_mock(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "suite":
        return _cmd_suite(args)
    if args.command == "sweep":
        return _cmd_sweep(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "ci-gate":
        return _cmd_ci_gate(args)
    return _cmd_compare(args)


def _fail(message: str) -> int:
    print(f"infer-bench: error: {message}", file=sys.stderr)
    return EXIT_RUNTIME_ERROR


# --------------------------------------------------------------------------- engines


def _cmd_engines(args: argparse.Namespace) -> int:
    engines = discover_engines()
    if args.as_json:
        print(json.dumps([engine.to_dict() for engine in engines], indent=2, ensure_ascii=False))
        return EXIT_OK

    print(f"{'engine':<10}{'status':<14}{'modes':<12}{'source':<12}detail")
    print("-" * _RULE_WIDTH)
    for engine in engines:
        status = "available" if engine.available else "unavailable"
        modes = ",".join(engine.modes)
        source = engine.source or "-"
        if engine.executable:
            detail = engine.executable
        elif engine.available:
            detail = "in-process"
        elif engine.build_hint:
            detail = f"build: {engine.build_hint}"
        else:
            detail = "-"
        print(f"{engine.name:<10}{status:<14}{modes:<12}{source:<12}{detail}")
    return EXIT_OK


# --------------------------------------------------------------------------- mock


def _mock_config(args: argparse.Namespace) -> MockConfig:
    return MockConfig(
        host=args.host,
        port=args.port,
        ttft_ms=args.ttft_ms,
        itl_ms=args.itl_ms,
        default_output_tokens=args.output_tokens,
        prefix_cache_ttft_factor=args.prefix_factor,
        fail_rate=args.fail_rate,
        disconnect_after_tokens=args.disconnect_after_tokens,
    )


def _cmd_mock(args: argparse.Namespace) -> int:
    config = _mock_config(args)
    require_fault_injection = (
        config.fail_rate != 0.0 or config.disconnect_after_tokens is not None
    )
    try:
        engine = resolve_engine(
            args.engine,
            mode="mock",
            engine_bin=args.engine_bin,
            require_fault_injection=require_fault_injection,
        )
    except (EngineUnavailableError, ValueError) as exc:
        return _fail(str(exc))

    if engine.name == "python":
        try:
            asyncio.run(_serve_mock(config))
        except KeyboardInterrupt:
            # Ctrl+C is a requested shutdown, not an error.
            print("infer-bench mock: stopped", file=sys.stderr)
        except OSError as exc:
            return _fail(f"cannot serve on {args.host}:{args.port}: {exc}")
        return EXIT_OK

    try:
        code = serve_mock_subprocess(engine, config)
    except (EngineUnavailableError, EngineExecutionError, OSError, ValueError) as exc:
        return _fail(str(exc))
    if code != EXIT_OK:
        return _fail(f"mock engine '{engine.name}' exited with code {code}")
    return EXIT_OK


async def _serve_mock(config: MockConfig) -> None:
    """Serve until SIGINT/SIGTERM (or Ctrl+C where signal handlers are unavailable)."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            # Not supported on this platform/thread; KeyboardInterrupt fallback applies.
            continue
        installed.append(sig)
    try:
        async with MockSSEServer(config) as server:
            print(f"infer-bench mock listening on {server.base_url}", flush=True)
            print("press Ctrl+C to stop", flush=True)
            await stop.wait()
            print("infer-bench mock: shutting down", flush=True)
    finally:
        for sig in installed:
            loop.remove_signal_handler(sig)


# --------------------------------------------------------------------------- run


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        load_scenario(args.scenario)
    except FileNotFoundError:
        return _fail(f"scenario file not found: {args.scenario}")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(f"invalid scenario {args.scenario}: {exc}")

    try:
        engine = resolve_engine(args.engine, mode="run", engine_bin=args.engine_bin)
    except (EngineUnavailableError, ValueError) as exc:
        return _fail(str(exc))

    out_path = Path(args.out)
    try:
        report = run_with_engine(
            engine,
            scenario_path=args.scenario,
            target_url=args.target,
            out_path=out_path,
            api_key=args.api_key,
        )
    except KeyboardInterrupt:
        return _fail("benchmark run interrupted before the report was written")
    except (EngineUnavailableError, EngineExecutionError, OSError, ValueError) as exc:
        return _fail(f"benchmark run failed: {exc}")

    _print_report_summary(report, engine_name=engine.name)
    print(f"report written to: {out_path}")
    return EXIT_OK


def _format_stats_row(name: str, stats: LatencyStats | None) -> str:
    if stats is None:
        return f"{name:<9}{'-':>6}{'-':>10}{'-':>10}{'-':>10}{'-':>10}{'-':>10}"
    return (
        f"{name:<9}{stats.count:>6}{stats.mean:>10.2f}{stats.p50:>10.2f}"
        f"{stats.p95:>10.2f}{stats.p99:>10.2f}{stats.max:>10.2f}"
    )


def _print_report_summary(
    report: BenchmarkReport, *, engine_name: str | None = None
) -> None:
    print("=" * _RULE_WIDTH)
    print(f"{'scenario':<20}{report.scenario}")
    if engine_name is not None:
        print(f"{'engine':<20}{engine_name}")
    print(f"{'target':<20}{report.target_url}")
    print(f"{'duration':<20}{report.duration_s:.3f} s")
    print(f"{'requests':<20}{report.total_requests} total, ", end="")
    print(f"{report.completed_requests} ok, {report.failed_requests} failed")
    print(f"{'error rate':<20}{report.error_rate * 100.0:.2f}%")
    print(f"{'throughput':<20}{report.rps:.2f} req/s, {report.output_tokens_per_sec:.2f} tok/s")
    print("-" * _RULE_WIDTH)
    print(f"{'metric':<9}{'count':>6}{'mean':>10}{'p50':>10}{'p95':>10}{'p99':>10}{'max':>10}")
    for name, stats in (
        ("ttft_ms", report.ttft_ms),
        ("itl_ms", report.itl_ms),
        ("e2e_ms", report.e2e_ms),
    ):
        print(_format_stats_row(name, stats))
    if report.errors:
        print("-" * _RULE_WIDTH)
        print("errors: " + ", ".join(f"{kind}={count}" for kind, count in report.errors.items()))
    print("=" * _RULE_WIDTH)


# --------------------------------------------------------------------------- compare


class _CompareInputError(Exception):
    """A baseline/candidate report could not be read or parsed (exit code 1)."""


def _load_report(path: str) -> BenchmarkReport:
    report_path = Path(path)
    try:
        raw = report_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise _CompareInputError(f"report file not found: {report_path}") from exc
    except OSError as exc:
        raise _CompareInputError(f"cannot read report {report_path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _CompareInputError(f"report {report_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _CompareInputError(
            f"report {report_path} must be a JSON object, got {type(data).__name__}"
        )
    try:
        return BenchmarkReport.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _CompareInputError(
            f"report {report_path} has a missing or invalid field: {exc!r}"
        ) from exc


def _format_pct(value: float) -> str:
    if math.isinf(value):
        return "-inf%" if value < 0 else "+inf%"
    if value == 0.0:
        return "+0.00%"
    return f"{value:+.2f}%"


def _format_optional(value: float | None, unit: str) -> str:
    return "-" if value is None else f"{value:.2f}{unit}"


def _print_compare_summary(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    rules: CompareRules,
    result: CompareResult,
) -> None:
    print("=" * _RULE_WIDTH)
    print(f"{'baseline':<18}{baseline.scenario}  ({baseline.target_url})")
    print(f"{'candidate':<18}{candidate.scenario}  ({candidate.target_url})")
    print("-" * _RULE_WIDTH)
    print(f"{'metric':<18}{'baseline':>12}{'candidate':>12}{'delta':>12}{'limit':>10}")
    rows = (
        (
            "ttft_p95_ms",
            _format_optional(baseline.ttft_ms.p95 if baseline.ttft_ms else None, ""),
            _format_optional(candidate.ttft_ms.p95 if candidate.ttft_ms else None, ""),
            _format_pct(result.deltas[TTFT_P95_KEY]),
            f"+{rules.max_ttft_p95_pct:.2f}%",
        ),
        (
            "itl_p95_ms",
            _format_optional(baseline.itl_ms.p95 if baseline.itl_ms else None, ""),
            _format_optional(candidate.itl_ms.p95 if candidate.itl_ms else None, ""),
            _format_pct(result.deltas[ITL_P95_KEY]),
            f"+{rules.max_itl_p95_pct:.2f}%",
        ),
        (
            "throughput_tok_s",
            f"{baseline.output_tokens_per_sec:.2f}",
            f"{candidate.output_tokens_per_sec:.2f}",
            _format_pct(result.deltas[THROUGHPUT_KEY]),
            f"-{rules.max_throughput_drop_pct:.2f}%",
        ),
        (
            "candidate_error_rate",
            f"{baseline.error_rate:.4f}",
            f"{candidate.error_rate:.4f}",
            f"{result.deltas[ERROR_RATE_KEY]:.4f}",
            f"<={rules.max_error_rate:.4f}",
        ),
    )
    for label, base_text, cand_text, delta_text, limit_text in rows:
        print(f"{label:<18}{base_text:>12}{cand_text:>12}{delta_text:>12}{limit_text:>10}")
    print("-" * _RULE_WIDTH)
    print("note: a positive delta always means worse; throughput delta is the drop percent")
    print("-" * _RULE_WIDTH)
    if result.passed:
        print("SLO gate: PASS")
    else:
        print(f"SLO gate: FAIL ({len(result.failures)} failure(s))")
        for failure in result.failures:
            print(f"  - {failure}")
    print("=" * _RULE_WIDTH)


def _cmd_compare(args: argparse.Namespace) -> int:
    thresholds = (
        args.max_ttft_p95_pct,
        args.max_itl_p95_pct,
        args.max_throughput_drop_pct,
        args.max_error_rate,
    )
    if any(threshold < 0 for threshold in thresholds):
        return _fail("SLO thresholds must be >= 0")

    rules = CompareRules(
        max_ttft_p95_pct=args.max_ttft_p95_pct,
        max_itl_p95_pct=args.max_itl_p95_pct,
        max_throughput_drop_pct=args.max_throughput_drop_pct,
        max_error_rate=args.max_error_rate,
    )
    try:
        baseline = _load_report(args.baseline)
        candidate = _load_report(args.candidate)
    except _CompareInputError as exc:
        return _fail(str(exc))

    result = compare_reports(baseline, candidate, rules)
    _print_compare_summary(baseline, candidate, rules, result)
    return EXIT_OK if result.passed else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- suite


def _redact_api_key(message: str, api_key: str | None) -> str:
    return message.replace(api_key, "***") if api_key else message


def _single_line(message: str) -> str:
    return " ".join(message.split())


def _extract_api_key(argv: list[str]) -> str | None:
    for index, token in enumerate(argv):
        if token == "--api-key" and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith("--api-key="):
            return token.split("=", 1)[1]
    return None


def _cmd_suite(args: argparse.Namespace) -> int:
    try:
        config = load_suite(args.config)
    except FileNotFoundError:
        return _fail(
            _redact_api_key(
                _single_line(f"suite config file not found: {args.config}"), args.api_key
            )
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(
            _redact_api_key(
                _single_line(f"invalid suite config {args.config}: {exc}"), args.api_key
            )
        )

    try:
        report = run_suite(
            config,
            out_dir=args.out_dir,
            target_url=args.target,
            api_key=args.api_key,
        )
    except KeyboardInterrupt:
        return _fail("benchmark suite interrupted before artifacts were written")
    except (
        EngineUnavailableError,
        EngineExecutionError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    out_dir = Path(args.out_dir)
    rendered = render_suite_markdown(report)
    output = (
        rendered.rstrip("\n")
        + f"\nsummary written to: {out_dir / 'summary.json'}"
        + f"\nreport written to: {out_dir / 'report.md'}\n"
    )
    sys.stdout.write(_redact_api_key(output, args.api_key))
    return EXIT_OK if report.passed else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- sweep


def _cmd_sweep(args: argparse.Namespace) -> int:
    try:
        concurrencies = parse_concurrencies(args.concurrencies)
    except (TypeError, ValueError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    rules = SweepSloRules(
        max_ttft_p95_ms=args.max_ttft_p95_ms,
        max_itl_p95_ms=args.max_itl_p95_ms,
        max_e2e_p95_ms=args.max_e2e_p95_ms,
        max_error_rate=args.max_error_rate,
    )
    try:
        report = run_sweep(
            args.scenario,
            target_url=args.target,
            concurrencies=concurrencies,
            out_dir=args.out_dir,
            engine=args.engine,
            engine_bin=args.engine_bin,
            api_key=args.api_key,
            rules=rules,
            stop_on_violation=args.stop_on_violation,
        )
    except KeyboardInterrupt:
        return _fail("benchmark sweep interrupted before artifacts were written")
    except (
        EngineUnavailableError,
        EngineExecutionError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    out_dir = Path(args.out_dir)
    rendered = render_sweep_markdown(report)
    output = (
        rendered.rstrip("\n")
        + f"\nsummary written to: {out_dir / 'summary.json'}"
        + f"\nreport written to: {out_dir / 'report.md'}\n"
    )
    sys.stdout.write(_redact_api_key(output, args.api_key))
    return EXIT_OK if report.max_safe_concurrency is not None else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- report / ci-gate


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        written = write_dashboard_html(
            args.input,
            args.out,
            title=args.title,
            api_key=args.api_key,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))
    sys.stdout.write(_redact_api_key(f"dashboard written to: {written}\n", args.api_key))
    return EXIT_OK


def _cmd_ci_gate(args: argparse.Namespace) -> int:
    try:
        summary = export_ci_gate(
            args.input,
            junit_out=args.junit_out,
            markdown_out=args.markdown_out,
            api_key=args.api_key,
        )
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    if args.as_json:
        output = json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"
    else:
        output = render_github_summary(summary, payload, api_key=args.api_key)
    sys.stdout.write(_redact_api_key(output, args.api_key))
    return EXIT_OK if summary.passed else EXIT_SLO_REGRESSION


if __name__ == "__main__":
    raise SystemExit(main())
