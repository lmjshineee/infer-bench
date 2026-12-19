"""CLI entrypoint for infer-bench (T03 + V2B–V8).

Implements the subcommands from SPEC §4 & V2B–V8
(``engines`` / ``mock`` / ``profile`` / ``probe`` / ``run`` / ``compare`` / ``suite`` /
``sweep`` / ``ladder`` / ``prefix-ab`` / ``parity`` / ``parity-ladder`` / ``calibrate`` /
``report`` / ``ci-gate``).

Exit-code contract:

* ``0`` -- success, or ``compare`` found no SLO regression.
* ``1`` -- runtime/usage problem: bad arguments, missing file, invalid JSON or an invalid
  report field. These are always reported as a one-line message on stderr, never as an
  uncaught traceback.
* ``2`` -- SLO/parity/calibration/CI gate failure on ``compare``, ``suite``, ``sweep``, ``parity``,
  ``parity-ladder``, ``calibrate``, or ``ci-gate``.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import math
import os
import signal
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import yaml

from infer_bench import __version__
from infer_bench._redaction import redact_text, redact_value
from infer_bench.calibration_dashboard import detect_calibration_report, write_calibration_html
from infer_bench.calibrator import (
    DEFAULT_OBJECTIVE_METRICS,
    DEFAULT_TUNABLE_PARAMS,
    calibrate_cost_model,
    render_calibration_markdown,
    write_calibration_artifacts,
)
from infer_bench.ci_gate import export_ci_gate, render_github_summary
from infer_bench.compare import (
    ERROR_RATE_KEY,
    ITL_P95_KEY,
    THROUGHPUT_KEY,
    TTFT_P95_KEY,
    compare_reports,
)
from infer_bench.dashboard import (
    detect_prefix_ab_report,
    write_dashboard_html,
    write_prefix_ab_html,
)
from infer_bench.dataset import load_jsonl_dataset, sample_dataset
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
from infer_bench.ladder_runner import (
    load_ladder_traces,
    run_concurrency_ladder,
    run_prefix_cache_ab,
)
from infer_bench.mock_server import MockSSEServer
from infer_bench.parity_dashboard import detect_parity_report, write_parity_html
from infer_bench.profiles import (
    TargetProfile,
    delete_profile,
    load_profiles,
    resolve_connection,
    resolve_profiles_path,
    save_profile,
)
from infer_bench.real_target import (
    LlamaServerConfig,
    load_trace,
    probe_target,
    run_real_benchmark,
    write_trace,
)
from infer_bench.scenario import load_scenario
from infer_bench.schemas import (
    BenchmarkReport,
    CompareResult,
    CompareRules,
    DatasetSample,
    LatencyStats,
    MockConfig,
    ParityRules,
    ScenarioConfig,
    SweepSloRules,
    TraceProvenance,
)
from infer_bench.sim_bridge import (
    build_ladder_parity_report,
    build_single_parity_report,
    render_parity_markdown,
    run_llm_server_replay,
    trace_to_sim_requests,
    write_parity_artifacts,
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


def _add_connection_args(
    subparser: argparse.ArgumentParser,
    *,
    target_help: str,
) -> None:
    subparser.add_argument(
        "--profile",
        default=None,
        help="saved target profile name from ~/.config/infer-bench/profiles.yaml",
    )
    subparser.add_argument("--target", default=None, help=target_help)
    subparser.add_argument("--api-key", default=None, help="bearer token sent to the target")
    subparser.add_argument(
        "--api-key-env",
        default=None,
        help="read bearer token from the named environment variable",
    )


def _add_llama_server_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--llama-model",
        default=None,
        help=(
            "path to a local GGUF model file to launch a managed llama-server "
            "(mutually exclusive with --target/--profile)"
        ),
    )
    subparser.add_argument(
        "--llama-bin",
        default=None,
        help="executable name or path for managed llama-server (default: llama-server)",
    )
    subparser.add_argument(
        "--llama-host",
        default=None,
        help="bind host for managed llama-server (default: 127.0.0.1)",
    )
    subparser.add_argument(
        "--llama-port",
        type=int,
        default=None,
        help="bind port for managed llama-server (default: 8099)",
    )
    subparser.add_argument(
        "--llama-parallel",
        type=int,
        default=None,
        help="parallel slots (-np) for managed llama-server (default: 8)",
    )
    subparser.add_argument(
        "--llama-ctx-size",
        type=int,
        default=None,
        help="context size (-c) for managed llama-server (default: 16384)",
    )
    subparser.add_argument(
        "--llama-gpu-layers",
        type=int,
        default=None,
        help="GPU layers (-ngl) for managed llama-server (default: 99)",
    )
    subparser.add_argument(
        "--llama-alias",
        default=None,
        help="optional served model alias (--alias) for managed llama-server",
    )
    subparser.add_argument(
        "--llama-cache-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "enable/disable server-side --cache-prompt for managed llama-server "
            "(default: enabled)"
        ),
    )
    subparser.add_argument(
        "--llama-slots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable/disable server-side --slots for managed llama-server (default: enabled)",
    )
    subparser.add_argument(
        "--llama-startup-timeout",
        type=float,
        default=None,
        help="readiness timeout in seconds for managed llama-server (default: 60.0)",
    )


def _add_sim_engine_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--max-batch",
        type=int,
        default=8,
        help="llm_server engine.maxBatchSize (default: 8)",
    )
    subparser.add_argument(
        "--prefill-chunk",
        type=int,
        default=512,
        help="llm_server engine.prefillChunkSize (default: 512)",
    )
    subparser.add_argument(
        "--max-batched-tokens",
        type=int,
        default=4096,
        help="llm_server engine.maxNumBatchedTokens (default: 4096)",
    )
    subparser.add_argument(
        "--kv-blocks",
        type=int,
        default=2048,
        help="llm_server engine.kv.totalBlocks (default: 2048)",
    )
    subparser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="llm_server engine.kv.blockSize (default: 16)",
    )


def _add_parity_rule_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--max-makespan-err-pct", type=float, default=None)
    subparser.add_argument("--max-ttft-p50-err-pct", type=float, default=None)
    subparser.add_argument("--max-ttft-p95-err-pct", type=float, default=None)
    subparser.add_argument("--max-tpot-p50-err-pct", type=float, default=None)
    subparser.add_argument("--max-e2e-p95-err-pct", type=float, default=None)
    subparser.add_argument("--max-throughput-err-pct", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``infer-bench`` argument parser (SPEC §4 contract)."""
    parser = _ArgumentParser(
        prog="infer-bench",
        description="Load-test an OpenAI-compatible streaming endpoint and gate SLO regressions.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar=(
            "{engines,mock,profile,probe,run,compare,suite,sweep,ladder,prefix-ab,"
            "parity,parity-ladder,calibrate,report,ci-gate}"
        ),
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

    profile = subparsers.add_parser(
        "profile",
        help="manage saved local target profiles (~/.config/infer-bench/profiles.yaml, 0600)",
        description="Save, list, or delete named target/API-key connection profiles.",
    )
    profile_sub = profile.add_subparsers(
        dest="profile_command",
        required=True,
        metavar="{set,list,delete}",
    )
    profile_set = profile_sub.add_parser(
        "set",
        help="create or update a saved target profile",
    )
    profile_set.add_argument("name", help="profile name (e.g. opencode-go, local-llama)")
    profile_set.add_argument("--target", required=True, help="base URL of the target server")
    profile_set.add_argument(
        "--api-key",
        default=None,
        help="bearer token to store (if omitted, prompts securely without echo)",
    )
    profile_set.add_argument(
        "--api-key-env",
        default=None,
        help="environment variable name to read the API key from at runtime",
    )
    profile_set.add_argument(
        "--no-api-key",
        action="store_true",
        help="save profile without an API key (skip interactive prompt)",
    )
    profile_set.add_argument(
        "--header",
        action="append",
        default=[],
        help="default HTTP header in 'Name: Value' format (repeatable)",
    )

    profile_list = profile_sub.add_parser(
        "list",
        help="list saved profiles with redacted auth summaries",
    )
    profile_list.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print saved profiles as secret-free JSON",
    )

    profile_delete = profile_sub.add_parser(
        "delete",
        help="delete a saved profile",
    )
    profile_delete.add_argument("name", help="profile name to delete")

    probe = subparsers.add_parser(
        "probe",
        help="probe an OpenAI-compatible or llama-server target endpoint",
        description="Inspect /v1/models and optional /health & /slots on a target server.",
    )
    _add_connection_args(
        probe,
        target_help="base URL of the target server (optional when --profile is set)",
    )
    probe.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="probe timeout in seconds (default: 5.0)",
    )
    probe.add_argument(
        "--header",
        action="append",
        default=[],
        help="extra HTTP header in 'Name: Value' format (repeatable)",
    )
    probe.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print TargetInfo as JSON",
    )

    run = subparsers.add_parser("run", help="run a load test from a YAML scenario")
    run.add_argument("--scenario", required=True, help="path to the scenario YAML file")
    _add_connection_args(
        run,
        target_help="base URL of the target server (optional when --profile is set)",
    )
    run.add_argument("--out", required=True, help="path of the JSON report to write")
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
    run.add_argument(
        "--dataset",
        default=None,
        help="optional JSONL dataset path (OpenAI/ShareGPT/prompt); uses real_target runner",
    )
    run.add_argument(
        "--dataset-bucket",
        choices=("short", "medium", "long"),
        default=None,
        help="optional prompt length bucket filter when --dataset is set",
    )
    run.add_argument(
        "--shared-prefix",
        default="",
        help="shared prefix string injected according to scenario.shared_prefix_ratio",
    )
    run.add_argument(
        "--trace-out",
        default=None,
        help="optional output path for per-request BenchmarkTrace JSON (for llm_server parity)",
    )
    run.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="optional sampling temperature forwarded in request JSON (e.g. 0.0)",
    )
    run.add_argument(
        "--cache-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="explicitly pass cache_prompt true/false in request JSON (for llama-server)",
    )
    run.add_argument(
        "--ttft-mode",
        choices=("first_non_empty", "content_only"),
        default=None,
        help="TTFT trigger rule in real_target mode (default: first_non_empty)",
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
    compare.add_argument(
        "--json-out",
        default=None,
        help="optional output path for CompareResult JSON (consumable by ci-gate)",
    )

    suite = subparsers.add_parser(
        "suite",
        help="run a multi-engine, multi-round benchmark matrix",
        description="Run a YAML-configured benchmark suite and write JSON/Markdown reports.",
    )
    suite.add_argument("--config", required=True, help="path to the suite YAML file")
    suite.add_argument("--out-dir", required=True, help="directory for suite artifacts")
    _add_connection_args(
        suite,
        target_help="base URL override for all cases (defaults to profile or suite YAML target)",
    )

    sweep = subparsers.add_parser(
        "sweep",
        help="run a concurrency ladder sweep and find the SLO capacity knee",
        description="Run each concurrency step, evaluate absolute SLO limits, and "
        "write JSON/Markdown capacity reports.",
    )
    sweep.add_argument("--scenario", required=True, help="path to the scenario YAML file")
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
    _add_connection_args(
        sweep,
        target_help="base URL of the target server (optional when --profile is set)",
    )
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

    ladder = subparsers.add_parser(
        "ladder",
        help="collect per-request real BenchmarkTrace artifacts across concurrency steps",
        description="Run a concurrency ladder against a target server and write manifest.json.",
    )
    ladder.add_argument("--scenario", required=True, help="path to the scenario YAML file")
    ladder.add_argument(
        "--concurrencies",
        required=True,
        help="comma-separated positive concurrency steps (for example: 1,2,4,8)",
    )
    ladder.add_argument("--out-dir", required=True, help="directory for ladder artifacts")
    _add_connection_args(
        ladder,
        target_help=(
            "base URL of the target server (optional when --profile or --llama-model is set)"
        ),
    )
    _add_llama_server_args(ladder)
    ladder.add_argument(
        "--dataset",
        default=None,
        help="optional JSONL dataset path (OpenAI/ShareGPT/prompt)",
    )
    ladder.add_argument(
        "--dataset-bucket",
        choices=("short", "medium", "long"),
        default=None,
        help="optional prompt length bucket filter when --dataset is set",
    )
    ladder.add_argument(
        "--shared-prefix",
        default="",
        help="shared prefix string injected according to scenario.shared_prefix_ratio",
    )
    ladder.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="optional sampling temperature forwarded in request JSON",
    )
    ladder.add_argument(
        "--cache-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="explicitly pass cache_prompt true/false in request JSON (for llama-server)",
    )
    ladder.add_argument(
        "--ttft-mode",
        choices=("first_non_empty", "content_only"),
        default="first_non_empty",
        help="TTFT trigger rule in real_target mode (default: first_non_empty)",
    )

    prefix_ab = subparsers.add_parser(
        "prefix-ab",
        help="run paired cold/warm prefix-cache A/B benchmarks and measure TTFT speedup",
        description="Execute paired cache_prompt=false and cache_prompt=true runs against a "
        "target server and write cold_trace.json, warm_trace.json, and prefix_cache_ab.json.",
    )
    prefix_ab.add_argument("--scenario", required=True, help="path to the scenario YAML file")
    prefix_ab.add_argument(
        "--out-dir",
        required=True,
        help="directory for cold_trace.json, warm_trace.json, and prefix_cache_ab.json",
    )
    _add_connection_args(
        prefix_ab,
        target_help=(
            "base URL of the target server (optional when --profile or --llama-model is set)"
        ),
    )
    _add_llama_server_args(prefix_ab)
    prefix_ab.add_argument(
        "--dataset",
        default=None,
        help="optional JSONL dataset path (OpenAI/ShareGPT/prompt)",
    )
    prefix_ab.add_argument(
        "--dataset-bucket",
        choices=("short", "medium", "long"),
        default=None,
        help="optional prompt length bucket filter when --dataset is set",
    )
    prefix_ab.add_argument(
        "--shared-prefix",
        default="",
        help="shared prefix string injected according to scenario.shared_prefix_ratio",
    )
    prefix_ab.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="optional sampling temperature forwarded in request JSON",
    )
    prefix_ab.add_argument(
        "--ttft-mode",
        choices=("first_non_empty", "content_only"),
        default="first_non_empty",
        help="TTFT trigger rule in real_target mode (default: first_non_empty)",
    )
    prefix_ab.add_argument(
        "--html-out",
        default=None,
        help="optional output path to also render standalone HTML/SVG prefix-ab dashboard",
    )
    prefix_ab.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print PrefixCacheComparison as JSON",
    )

    parity = subparsers.add_parser(
        "parity",
        help="replay real trace(s) through llm_server and generate a Real-vs-Sim parity report",
        description="Compare measured real-model traces against llm_server headless simulations.",
    )
    parity.add_argument(
        "--trace",
        default=None,
        help="path to a single BenchmarkTrace JSON file (mutually exclusive with --step)",
    )
    parity.add_argument(
        "--step",
        action="append",
        default=[],
        help="ladder step mapping '<concurrency>=<trace.json>' (repeatable)",
    )
    parity.add_argument(
        "--llm-server-dir",
        required=True,
        help="path to the local llm_server repository containing src/cli/replay.ts",
    )
    parity.add_argument("--out-dir", required=True, help="directory for parity.json and parity.md")
    parity.add_argument(
        "--profile",
        default="measured-m5-q4-0.5b",
        help="llm_server cost profile id (default: measured-m5-q4-0.5b)",
    )
    _add_sim_engine_args(parity)
    parity.add_argument(
        "--default-prefix-tokens",
        type=int,
        default=None,
        help="fallback prefix token count for requests with prefix_group='shared'",
    )
    parity.add_argument("--title", default=None, help="optional custom parity report title")
    parity.add_argument(
        "--html-out",
        default=None,
        help="optional output path to also render standalone HTML/SVG parity dashboard",
    )
    parity.add_argument("--api-key", default=None, help="optional secret to redact from outputs")
    _add_parity_rule_args(parity)

    parity_ladder = subparsers.add_parser(
        "parity-ladder",
        help="replay a ladder manifest through llm_server and generate a parity report",
        description="Load a ladder manifest, replay every step through llm_server, and "
        "write parity JSON/Markdown artifacts.",
    )
    parity_ladder.add_argument("--manifest", required=True, help="path to ladder manifest.json")
    parity_ladder.add_argument(
        "--llm-server-dir",
        required=True,
        help="path to the local llm_server repository containing src/cli/replay.ts",
    )
    parity_ladder.add_argument(
        "--out-dir", required=True, help="directory for parity.json and parity.md"
    )
    parity_ladder.add_argument(
        "--profile",
        default="measured-m5-q4-0.5b",
        help="llm_server cost profile id (default: measured-m5-q4-0.5b)",
    )
    _add_sim_engine_args(parity_ladder)
    parity_ladder.add_argument(
        "--default-prefix-tokens",
        type=int,
        default=None,
        help="fallback prefix token count for requests with prefix_group='shared'",
    )
    parity_ladder.add_argument("--title", default=None)
    parity_ladder.add_argument("--html-out", default=None)
    parity_ladder.add_argument("--api-key", default=None)
    _add_parity_rule_args(parity_ladder)

    calibrate = subparsers.add_parser(
        "calibrate",
        help="fit llm_server cost model parameters from measured ladder traces with holdout",
        description="Calibrate llm_server cost model overrides on fit concurrencies and "
        "verify holdout concurrencies.",
    )
    calibrate.add_argument("--manifest", required=True, help="path to ladder manifest.json")
    calibrate.add_argument(
        "--llm-server-dir",
        required=True,
        help="path to the local llm_server repository containing src/cli/replay.ts",
    )
    calibrate.add_argument(
        "--out-dir",
        required=True,
        help="directory for calibration.json and calibration.md",
    )
    calibrate.add_argument("--base-profile", default="measured-m5-q4-0.5b")
    calibrate.add_argument(
        "--base-cost",
        default=None,
        help="path to a JSON file containing base cost model parameters",
    )
    calibrate.add_argument(
        "--base-cost-json",
        default=None,
        help="inline JSON object of base cost model parameters",
    )
    calibrate.add_argument("--calibrated-profile-id", default="calibrated-v8")
    calibrate.add_argument(
        "--holdout",
        default=None,
        help="comma-separated holdout concurrencies (default: automatic split)",
    )
    calibrate.add_argument("--tunable-param", action="append", default=None)
    calibrate.add_argument("--objective-metric", action="append", default=None)
    calibrate.add_argument("--max-evaluations", type=int, default=40)
    _add_sim_engine_args(calibrate)
    calibrate.add_argument("--title", default=None)
    calibrate.add_argument("--html-out", default=None)
    calibrate.add_argument("--api-key", default=None)
    _add_parity_rule_args(calibrate)

    report = subparsers.add_parser(
        "report",
        help=(
            "render an offline HTML/SVG dashboard from run, suite, sweep, "
            "prefix-ab, parity, or calibration JSON"
        ),
        description="Generate a zero-dependency standalone HTML5 + inline SVG report.",
    )
    report.add_argument(
        "--input",
        required=True,
        help="path to run/suite/sweep/prefix-ab/parity/calibration JSON report",
    )
    report.add_argument("--out", required=True, help="output path for standalone HTML report")
    report.add_argument(
        "--trace",
        default=None,
        help="optional BenchmarkTrace JSON attached when rendering a parity report",
    )
    report.add_argument("--title", default=None, help="optional custom page title")
    report.add_argument(
        "--api-key",
        default=None,
        help="optional secret value to redact from rendered HTML",
    )

    ci_gate = subparsers.add_parser(
        "ci-gate",
        help=(
            "export JUnit XML and GitHub Actions summary from compare, suite, "
            "sweep, parity, or calibration JSON"
        ),
        description="Evaluate a report JSON artifact and export CI gate outputs.",
    )
    ci_gate.add_argument(
        "--input",
        required=True,
        help="path to compare/suite/sweep/parity/calibration JSON report",
    )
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
        if effective_argv and effective_argv[0] in (
            "sweep",
            "ladder",
            "prefix-ab",
            "report",
            "ci-gate",
            "probe",
            "parity",
            "parity-ladder",
            "calibrate",
            "profile",
        ):
            return _fail(_redact_api_key(_single_line(str(exc)), secret))
        parser.print_usage(sys.stderr)
        return _fail(_redact_api_key(str(exc), secret))

    try:
        if args.command == "engines":
            return _cmd_engines(args)
        if args.command == "mock":
            return _cmd_mock(args)
        if args.command == "profile":
            return _cmd_profile(args)
        if args.command == "probe":
            return _cmd_probe(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "suite":
            return _cmd_suite(args)
        if args.command == "sweep":
            return _cmd_sweep(args)
        if args.command == "ladder":
            return _cmd_ladder(args)
        if args.command == "prefix-ab":
            return _cmd_prefix_ab(args)
        if args.command == "parity":
            return _cmd_parity(args)
        if args.command == "parity-ladder":
            return _cmd_parity_ladder(args)
        if args.command == "calibrate":
            return _cmd_calibrate(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "ci-gate":
            return _cmd_ci_gate(args)
        return _cmd_compare(args)
    except KeyboardInterrupt:
        return _fail("interrupted")
    except Exception as exc:
        effective_argv = sys.argv[1:] if argv is None else argv
        secret = _extract_api_key(effective_argv)
        detail = _single_line(str(exc) or type(exc).__name__)
        return _fail(_redact_api_key(detail, secret))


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
        except (OSError, ValueError) as exc:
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


# --------------------------------------------------------------------------- profile & probe


def _parse_header_flags(raw_headers: list[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for item in raw_headers:
        if ":" not in item:
            raise ValueError(f"invalid --header {item!r}; expected 'Name: Value'")
        name, value = item.split(":", 1)
        name = name.strip()
        value = value.strip()
        if not name:
            raise ValueError(f"invalid --header {item!r}; header name must be non-empty")
        headers[name] = value
    return headers


def _merge_headers(
    base: Mapping[str, str], override: Mapping[str, str]
) -> dict[str, str]:
    merged: dict[str, str] = dict(base)
    for key, value in override.items():
        for existing in [name for name in merged if name.lower() == key.lower()]:
            del merged[existing]
        merged[key] = value
    return merged


def _normalize_engine_target(target_url: str) -> str:
    """Strip a trailing '/v1' so engines that append '/v1/chat/completions' avoid '/v1/v1'."""
    cleaned = target_url.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3]
    return cleaned


@contextmanager
def _scenario_path_with_headers(
    scenario_path: str | Path,
    scenario: ScenarioConfig,
    profile_headers: Mapping[str, str],
) -> Iterator[Path]:
    """Yield original scenario path, or a temp YAML copy when profile headers are merged."""
    if not profile_headers:
        yield Path(scenario_path)
        return
    merged_headers = _merge_headers(profile_headers, scenario.extra_headers)
    payload = {
        "name": scenario.name,
        "model": scenario.model,
        "num_requests": scenario.num_requests,
        "max_concurrency": scenario.max_concurrency,
        "arrival_rate_rps": scenario.arrival_rate_rps,
        "prompt_chars": scenario.prompt_chars,
        "shared_prefix_ratio": scenario.shared_prefix_ratio,
        "max_tokens": scenario.max_tokens,
        "timeout_s": scenario.timeout_s,
        "seed": scenario.seed,
        "warmup_requests": scenario.warmup_requests,
        "include_usage": scenario.include_usage,
        "extra_headers": merged_headers,
    }
    with tempfile.TemporaryDirectory(prefix="infer-bench-profile-") as tmp_dir:
        temp_path = Path(tmp_dir) / Path(scenario_path).name
        content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(temp_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        yield temp_path


def _cmd_profile(args: argparse.Namespace) -> int:
    if args.profile_command == "list":
        try:
            profiles = load_profiles()
        except (OSError, ValueError, yaml.YAMLError) as exc:
            return _fail(_single_line(str(exc)))
        if args.as_json:
            payload = [profiles[name].to_public_dict() for name in sorted(profiles)]
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return EXIT_OK
        if not profiles:
            print(f"no profiles saved ({resolve_profiles_path()})")
            return EXIT_OK
        print(f"{'profile':<18}{'auth':<18}{'headers':<18}target")
        print("-" * _RULE_WIDTH)
        for name in sorted(profiles):
            prof = profiles[name]
            hdr_names = ",".join(prof.extra_headers.keys()) if prof.extra_headers else "-"
            print(f"{prof.name:<18}{prof.auth_summary():<18}{hdr_names:<18}{prof.target}")
        return EXIT_OK

    if args.profile_command == "delete":
        try:
            deleted = delete_profile(args.name)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            return _fail(_single_line(str(exc)))
        if not deleted:
            return _fail(f"profile {args.name!r} not found")
        print(f"profile '{args.name}' deleted")
        return EXIT_OK

    # profile set
    auth_flags = sum(
        (
            args.api_key is not None,
            args.api_key_env is not None,
            bool(args.no_api_key),
        )
    )
    if auth_flags > 1:
        return _fail(
            _redact_api_key(
                "specify at most one of --api-key, --api-key-env, or --no-api-key",
                args.api_key,
            )
        )

    entered_secret: str | None = args.api_key
    try:
        headers = _parse_header_flags(list(args.header or []))
        if auth_flags == 0:
            raw_key = getpass.getpass(
                f"API key for profile '{args.name}' (leave blank for none): "
            )
            entered_secret = raw_key if raw_key else None
        profile = TargetProfile(
            name=args.name,
            target=args.target,
            api_key=entered_secret,
            api_key_env=args.api_key_env,
            extra_headers=headers,
        )
        saved_path = save_profile(profile)
    except KeyboardInterrupt:
        return _fail("profile setup cancelled")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), entered_secret))

    print(
        f"profile '{profile.name}' saved to {saved_path} "
        f"(permissions: 0600, auth: {profile.auth_summary()})"
    )
    return EXIT_OK


def _cmd_probe(args: argparse.Namespace) -> int:
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=True,
        )
        assert effective_target is not None
        cli_headers = _parse_header_flags(list(args.header or []))
        headers = _merge_headers(profile_headers, cli_headers)
        info = asyncio.run(
            probe_target(
                effective_target,
                api_key=effective_api_key,
                extra_headers=headers or None,
                timeout_s=args.timeout,
            )
        )
    except (ValueError, RuntimeError, OSError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    if args.as_json:
        output = json.dumps(info.to_dict(), indent=2, ensure_ascii=False) + "\n"
        sys.stdout.write(_redact_api_key(output, effective_api_key))
        return EXIT_OK

    lines = [
        "=" * _RULE_WIDTH,
        f"{'target':<18}{info.target_url}",
        f"{'runtime':<18}{info.runtime}",
        f"{'healthy':<18}{info.healthy}",
        f"{'models':<18}{', '.join(info.models) if info.models else '-'}",
    ]
    if info.slots_total is not None:
        lines.append(f"{'slots':<18}{info.slots_idle}/{info.slots_total} idle")
    lines.append("=" * _RULE_WIDTH)
    sys.stdout.write(_redact_api_key("\n".join(lines) + "\n", effective_api_key))
    return EXIT_OK


# --------------------------------------------------------------------------- run


def _uses_real_target_mode(args: argparse.Namespace) -> bool:
    return any(
        (
            args.dataset is not None,
            args.dataset_bucket is not None,
            bool(args.shared_prefix),
            args.trace_out is not None,
            args.temperature is not None,
            args.cache_prompt is not None,
            args.ttft_mode is not None,
        )
    )


def _cmd_run(args: argparse.Namespace) -> int:
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=True,
        )
        assert effective_target is not None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    try:
        scenario = load_scenario(args.scenario)
    except FileNotFoundError:
        return _fail(
            _redact_api_key(f"scenario file not found: {args.scenario}", effective_api_key)
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        detail = _single_line(f"invalid scenario {args.scenario}: {exc}")
        return _fail(_redact_api_key(detail, effective_api_key))

    real_mode = _uses_real_target_mode(args)
    if real_mode:
        if args.engine != "python" or args.engine_bin is not None:
            return _fail(
                "--dataset/--trace-out/--temperature/--cache-prompt/--ttft-mode "
                "require --engine python (without --engine-bin)"
            )
        if args.dataset is None and (args.dataset_bucket is not None or args.shared_prefix):
            return _fail("--dataset-bucket and --shared-prefix require --dataset")

        samples = None
        if args.dataset is not None:
            try:
                loaded_samples, _summary = load_jsonl_dataset(args.dataset)
                samples = sample_dataset(
                    loaded_samples,
                    count=scenario.num_requests,
                    seed=scenario.seed,
                    bucket=args.dataset_bucket,
                    shared_prefix_ratio=scenario.shared_prefix_ratio,
                    shared_prefix=args.shared_prefix,
                )
            except (OSError, ValueError) as exc:
                return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

        effective_scenario = (
            replace(
                scenario,
                extra_headers=_merge_headers(profile_headers, scenario.extra_headers),
            )
            if profile_headers
            else scenario
        )
        provenance = TraceProvenance(
            source="measured",
            runtime="openai-compatible",
            model=effective_scenario.model,
            dataset_path=str(args.dataset) if args.dataset is not None else None,
            temperature=args.temperature,
            cache_prompt=args.cache_prompt,
            ttft_mode=args.ttft_mode or "first_non_empty",
        )
        out_path = Path(args.out)
        try:
            trace = asyncio.run(
                run_real_benchmark(
                    effective_scenario,
                    effective_target,
                    api_key=effective_api_key,
                    samples=samples,
                    temperature=args.temperature,
                    cache_prompt=args.cache_prompt,
                    ttft_mode=args.ttft_mode or "first_non_empty",
                    provenance=provenance,
                )
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report_payload = redact_value(trace.report.to_dict(), effective_api_key)
            report_text = _redact_api_key(
                json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
                effective_api_key,
            )
            out_path.write_text(report_text, encoding="utf-8")
            if args.trace_out is not None:
                write_trace(trace, args.trace_out, api_key=effective_api_key)
        except KeyboardInterrupt:
            return _fail("benchmark run interrupted before the report was written")
        except (OSError, ValueError, RuntimeError) as exc:
            detail = _single_line(f"benchmark run failed: {exc}")
            return _fail(_redact_api_key(detail, effective_api_key))

        _print_report_summary(
            trace.report, engine_name="python (real-target)", api_key=effective_api_key
        )
        print(_redact_api_key(f"report written to: {out_path}", effective_api_key))
        if args.trace_out is not None:
            print(_redact_api_key(f"trace written to: {args.trace_out}", effective_api_key))
        return EXIT_OK

    try:
        engine = resolve_engine(args.engine, mode="run", engine_bin=args.engine_bin)
    except (EngineUnavailableError, ValueError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    out_path = Path(args.out)
    engine_target = _normalize_engine_target(effective_target)
    try:
        with _scenario_path_with_headers(args.scenario, scenario, profile_headers) as scen_path:
            report = run_with_engine(
                engine,
                scenario_path=scen_path,
                target_url=engine_target,
                out_path=out_path,
                api_key=effective_api_key,
            )
    except KeyboardInterrupt:
        return _fail("benchmark run interrupted before the report was written")
    except (EngineUnavailableError, EngineExecutionError, OSError, ValueError) as exc:
        return _fail(_redact_api_key(f"benchmark run failed: {exc}", effective_api_key))

    _print_report_summary(report, engine_name=engine.name, api_key=effective_api_key)
    print(_redact_api_key(f"report written to: {out_path}", effective_api_key))
    return EXIT_OK


def _format_stats_row(name: str, stats: LatencyStats | None) -> str:
    if stats is None:
        return f"{name:<9}{'-':>6}{'-':>10}{'-':>10}{'-':>10}{'-':>10}{'-':>10}"
    return (
        f"{name:<9}{stats.count:>6}{stats.mean:>10.2f}{stats.p50:>10.2f}"
        f"{stats.p95:>10.2f}{stats.p99:>10.2f}{stats.max:>10.2f}"
    )


def _print_report_summary(
    report: BenchmarkReport,
    *,
    engine_name: str | None = None,
    api_key: str | None = None,
) -> None:
    print("=" * _RULE_WIDTH)
    print(f"{'scenario':<20}{_redact_api_key(report.scenario, api_key)}")
    if engine_name is not None:
        print(f"{'engine':<20}{engine_name}")
    print(f"{'target':<20}{_redact_api_key(report.target_url, api_key)}")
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
        errors_text = ", ".join(
            f"{_redact_api_key(str(kind), api_key)}={count}"
            for kind, count in report.errors.items()
        )
        print("errors: " + errors_text)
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
    if any(not math.isfinite(threshold) or threshold < 0 for threshold in thresholds):
        return _fail("SLO thresholds must be finite numbers >= 0")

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
    if args.json_out is not None:
        json_out_path = Path(args.json_out)
        try:
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            json_out_path.write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:
            return _fail(f"cannot write compare JSON {json_out_path}: {exc}")
        print(f"compare json written to: {json_out_path}")
    return EXIT_OK if result.passed else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- suite


def _redact_api_key(message: str, api_key: str | None) -> str:
    return redact_text(message, api_key)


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
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=False,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    try:
        config = load_suite(args.config)
    except FileNotFoundError:
        return _fail(
            _redact_api_key(
                _single_line(f"suite config file not found: {args.config}"), effective_api_key
            )
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _fail(
            _redact_api_key(
                _single_line(f"invalid suite config {args.config}: {exc}"), effective_api_key
            )
        )

    raw_target = effective_target if effective_target is not None else config.target
    engine_target = (
        _normalize_engine_target(raw_target)
        if isinstance(raw_target, str) and raw_target.strip()
        else None
    )
    try:
        with ExitStack() as stack:
            effective_config = config
            if profile_headers:
                rewritten_paths: dict[str, str] = {}
                updated_cases = []
                for case in config.cases:
                    if case.scenario not in rewritten_paths:
                        loaded_scenario = load_scenario(case.scenario)
                        temp_path = stack.enter_context(
                            _scenario_path_with_headers(
                                case.scenario, loaded_scenario, profile_headers
                            )
                        )
                        rewritten_paths[case.scenario] = str(temp_path)
                    updated_cases.append(
                        replace(case, scenario=rewritten_paths[case.scenario])
                    )
                effective_config = replace(config, cases=tuple(updated_cases))
            report = run_suite(
                effective_config,
                out_dir=args.out_dir,
                target_url=engine_target,
                api_key=effective_api_key,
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
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    out_dir = Path(args.out_dir)
    rendered = render_suite_markdown(report)
    output = (
        rendered.rstrip("\n")
        + f"\nsummary written to: {out_dir / 'summary.json'}"
        + f"\nreport written to: {out_dir / 'report.md'}\n"
    )
    sys.stdout.write(_redact_api_key(output, effective_api_key))
    return EXIT_OK if report.passed else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- sweep


def _cmd_sweep(args: argparse.Namespace) -> int:
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=True,
        )
        assert effective_target is not None
        concurrencies = parse_concurrencies(args.concurrencies)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    rules = SweepSloRules(
        max_ttft_p95_ms=args.max_ttft_p95_ms,
        max_itl_p95_ms=args.max_itl_p95_ms,
        max_e2e_p95_ms=args.max_e2e_p95_ms,
        max_error_rate=args.max_error_rate,
    )
    engine_target = _normalize_engine_target(effective_target)
    try:
        if profile_headers:
            scenario = load_scenario(args.scenario)
            with _scenario_path_with_headers(args.scenario, scenario, profile_headers) as scen_path:
                report = run_sweep(
                    scen_path,
                    target_url=engine_target,
                    concurrencies=concurrencies,
                    out_dir=args.out_dir,
                    engine=args.engine,
                    engine_bin=args.engine_bin,
                    api_key=effective_api_key,
                    rules=rules,
                    stop_on_violation=args.stop_on_violation,
                )
        else:
            report = run_sweep(
                args.scenario,
                target_url=engine_target,
                concurrencies=concurrencies,
                out_dir=args.out_dir,
                engine=args.engine,
                engine_bin=args.engine_bin,
                api_key=effective_api_key,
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
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    out_dir = Path(args.out_dir)
    rendered = render_sweep_markdown(report)
    output = (
        rendered.rstrip("\n")
        + f"\nsummary written to: {out_dir / 'summary.json'}"
        + f"\nreport written to: {out_dir / 'report.md'}\n"
    )
    sys.stdout.write(_redact_api_key(output, effective_api_key))
    return EXIT_OK if report.max_safe_concurrency is not None else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- ladder & parity


def _prepare_real_target_workload(
    args: argparse.Namespace,
    profile_headers: Mapping[str, str],
) -> tuple[ScenarioConfig, list[DatasetSample] | None]:
    scenario = load_scenario(args.scenario)
    if args.dataset is None and (args.dataset_bucket is not None or args.shared_prefix):
        raise ValueError("--dataset-bucket and --shared-prefix require --dataset")
    samples = None
    if args.dataset is not None:
        loaded_samples, _summary = load_jsonl_dataset(args.dataset)
        samples = sample_dataset(
            loaded_samples,
            count=scenario.num_requests,
            seed=scenario.seed,
            bucket=args.dataset_bucket,
            shared_prefix_ratio=scenario.shared_prefix_ratio,
            shared_prefix=args.shared_prefix,
        )
    effective_scenario = (
        replace(
            scenario,
            extra_headers=_merge_headers(profile_headers, scenario.extra_headers),
        )
        if profile_headers
        else scenario
    )
    return effective_scenario, samples


_LLAMA_SECONDARY_FLAGS: tuple[tuple[str, str], ...] = (
    ("llama_bin", "--llama-bin"),
    ("llama_host", "--llama-host"),
    ("llama_port", "--llama-port"),
    ("llama_parallel", "--llama-parallel"),
    ("llama_ctx_size", "--llama-ctx-size"),
    ("llama_gpu_layers", "--llama-gpu-layers"),
    ("llama_alias", "--llama-alias"),
    ("llama_cache_prompt", "--llama-cache-prompt"),
    ("llama_slots", "--llama-slots"),
    ("llama_startup_timeout", "--llama-startup-timeout"),
)


def _build_llama_server_config(
    args: argparse.Namespace,
    *,
    api_key: str | None,
) -> LlamaServerConfig | None:
    if args.llama_model is None:
        for attr, flag in _LLAMA_SECONDARY_FLAGS:
            if getattr(args, attr) is not None:
                raise ValueError(f"{flag} requires --llama-model")
        return None
    if args.target is not None or args.profile is not None:
        raise ValueError("--llama-model cannot be combined with --target or --profile")
    model_path = Path(args.llama_model)
    if not model_path.is_file():
        raise ValueError(f"--llama-model file not found: {args.llama_model}")
    return LlamaServerConfig(
        model_path=model_path,
        host="127.0.0.1" if args.llama_host is None else args.llama_host,
        port=8099 if args.llama_port is None else args.llama_port,
        parallel=8 if args.llama_parallel is None else args.llama_parallel,
        ctx_size=16384 if args.llama_ctx_size is None else args.llama_ctx_size,
        gpu_layers=99 if args.llama_gpu_layers is None else args.llama_gpu_layers,
        cache_prompt=True if args.llama_cache_prompt is None else args.llama_cache_prompt,
        slots=True if args.llama_slots is None else args.llama_slots,
        alias=args.llama_alias,
        api_key=api_key,
        executable="llama-server" if args.llama_bin is None else args.llama_bin,
        startup_timeout_s=(
            60.0 if args.llama_startup_timeout is None else args.llama_startup_timeout
        ),
    )


def _cmd_ladder(args: argparse.Namespace) -> int:
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=args.llama_model is None,
        )
        llama_config = _build_llama_server_config(args, api_key=effective_api_key)
        if llama_config is None:
            assert effective_target is not None
            target_url: str | None = _normalize_engine_target(effective_target)
        else:
            target_url = None
        effective_scenario, samples = _prepare_real_target_workload(args, profile_headers)
        manifest = asyncio.run(
            run_concurrency_ladder(
                effective_scenario,
                args.concurrencies,
                args.out_dir,
                target_url=target_url,
                llama_config=llama_config,
                api_key=effective_api_key,
                samples=samples,
                temperature=args.temperature,
                cache_prompt=args.cache_prompt,
                ttft_mode=args.ttft_mode,
                dataset_path=str(args.dataset) if args.dataset is not None else None,
            )
        )
    except KeyboardInterrupt:
        return _fail("concurrency ladder interrupted before manifest was written")
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    manifest_path = Path(args.out_dir) / "manifest.json"
    summary_lines = [
        f"scenario: {manifest.scenario}",
        f"concurrencies: {','.join(str(c) for c in manifest.concurrencies)}",
        f"steps completed: {len(manifest.steps)}",
    ]
    if manifest.provenance.model_sha256:
        summary_lines.append(f"model sha256: {manifest.provenance.model_sha256}")
    summary_lines.append(f"manifest written to: {manifest_path}")
    sys.stdout.write(_redact_api_key("\n".join(summary_lines) + "\n", effective_api_key))
    return EXIT_OK


def _cmd_prefix_ab(args: argparse.Namespace) -> int:
    effective_api_key: str | None = args.api_key
    try:
        effective_target, effective_api_key, profile_headers = resolve_connection(
            target=args.target,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            profile_name=args.profile,
            require_target=args.llama_model is None,
        )
        llama_config = _build_llama_server_config(args, api_key=effective_api_key)
        if llama_config is None:
            assert effective_target is not None
            target_url: str | None = _normalize_engine_target(effective_target)
        else:
            target_url = None
        effective_scenario, samples = _prepare_real_target_workload(args, profile_headers)
        comparison = asyncio.run(
            run_prefix_cache_ab(
                effective_scenario,
                args.out_dir,
                target_url=target_url,
                llama_config=llama_config,
                api_key=effective_api_key,
                samples=samples,
                temperature=args.temperature,
                ttft_mode=args.ttft_mode,
                dataset_path=str(args.dataset) if args.dataset is not None else None,
            )
        )
        html_written: Path | None = None
        if args.html_out is not None:
            html_written = write_prefix_ab_html(
                Path(args.out_dir) / "prefix_cache_ab.json",
                args.html_out,
                api_key=effective_api_key,
            )
    except KeyboardInterrupt:
        return _fail("prefix cache A/B interrupted before comparison was written")
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), effective_api_key))

    if args.as_json:
        payload = redact_value(comparison.to_dict(), effective_api_key)
        output = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        sys.stdout.write(_redact_api_key(output, effective_api_key))
        return EXIT_OK

    out_dir = Path(args.out_dir)
    cold_p50 = (
        f"{comparison.cold_ttft_p50_ms:.2f} ms"
        if comparison.cold_ttft_p50_ms is not None
        else "n/a"
    )
    warm_p50 = (
        f"{comparison.warm_ttft_p50_ms:.2f} ms"
        if comparison.warm_ttft_p50_ms is not None
        else "n/a"
    )
    if comparison.ttft_p50_speedup is not None and comparison.ttft_p50_reduction_pct is not None:
        speedup_text = (
            f"{comparison.ttft_p50_speedup:.2f}x ({comparison.ttft_p50_reduction_pct:+.1f}%)"
        )
    else:
        speedup_text = "n/a"
    summary_lines = [
        f"scenario: {comparison.scenario}",
        f"cold ttft p50: {cold_p50}",
        f"warm ttft p50: {warm_p50}",
        f"ttft p50 speedup: {speedup_text}",
        (
            "warm cache hit rate: "
            f"{comparison.warm_cache_hit_rate * 100:.1f}% "
            f"({comparison.warm_cached_tokens_total}/{comparison.warm_prompt_tokens_total} tokens)"
        ),
    ]
    if comparison.provenance.model_sha256:
        summary_lines.append(f"model sha256: {comparison.provenance.model_sha256}")
    summary_lines.extend(
        [
            f"cold trace written to: {out_dir / 'cold_trace.json'}",
            f"warm trace written to: {out_dir / 'warm_trace.json'}",
            f"prefix cache ab written to: {out_dir / 'prefix_cache_ab.json'}",
        ]
    )
    if html_written is not None:
        summary_lines.append(f"prefix cache ab dashboard written to: {html_written}")
    sys.stdout.write(_redact_api_key("\n".join(summary_lines) + "\n", effective_api_key))
    return EXIT_OK


def _parse_parity_steps(raw_steps: list[str]) -> dict[int, Path]:
    steps: dict[int, Path] = {}
    for raw in raw_steps:
        if "=" not in raw:
            raise ValueError(f"invalid --step {raw!r}; expected '<concurrency>=<trace.json>'")
        conc_text, path_text = raw.split("=", 1)
        try:
            concurrency = int(conc_text.strip())
        except ValueError as exc:
            raise ValueError(f"invalid concurrency in --step {raw!r}") from exc
        if concurrency <= 0:
            raise ValueError(f"concurrency in --step {raw!r} must be positive")
        if concurrency in steps:
            raise ValueError(f"duplicate concurrency {concurrency} in --step")
        trace_path = path_text.strip()
        if not trace_path:
            raise ValueError(f"missing trace path in --step {raw!r}")
        steps[concurrency] = Path(trace_path)
    return steps


def _cmd_parity(args: argparse.Namespace) -> int:
    has_single = args.trace is not None
    has_steps = bool(args.step)
    if has_single == has_steps:
        return _fail("specify exactly one of --trace <trace.json> or --step <c>=<trace.json>")

    rules = ParityRules(
        max_makespan_err_pct=args.max_makespan_err_pct,
        max_ttft_p50_err_pct=args.max_ttft_p50_err_pct,
        max_ttft_p95_err_pct=args.max_ttft_p95_err_pct,
        max_tpot_p50_err_pct=args.max_tpot_p50_err_pct,
        max_e2e_p95_err_pct=args.max_e2e_p95_err_pct,
        max_throughput_err_pct=args.max_throughput_err_pct,
    )
    try:
        if has_single:
            trace = load_trace(args.trace)
            sim_requests = trace_to_sim_requests(
                trace, default_prefix_tokens=args.default_prefix_tokens
            )
            sim_runs = run_llm_server_replay(
                sim_requests,
                llm_server_dir=args.llm_server_dir,
                profile=args.profile,
                max_batch_size=args.max_batch,
                prefill_chunk_size=args.prefill_chunk,
                max_num_batched_tokens=args.max_batched_tokens,
                kv_blocks=args.kv_blocks,
                block_size=args.block_size,
            )
            report = build_single_parity_report(
                trace, sim_runs, title=args.title, rules=rules
            )
            attached_trace_path: str | Path | None = args.trace
        else:
            step_paths = _parse_parity_steps(list(args.step))
            step_traces = {}
            step_sim_runs = {}
            for concurrency, trace_path in sorted(step_paths.items()):
                trace = load_trace(trace_path)
                sim_requests = trace_to_sim_requests(
                    trace, default_prefix_tokens=args.default_prefix_tokens
                )
                step_traces[concurrency] = trace
                step_sim_runs[concurrency] = run_llm_server_replay(
                    sim_requests,
                    llm_server_dir=args.llm_server_dir,
                    profile=args.profile,
                    max_batch_size=args.max_batch,
                    prefill_chunk_size=args.prefill_chunk,
                    max_num_batched_tokens=args.max_batched_tokens,
                    kv_blocks=args.kv_blocks,
                    block_size=args.block_size,
                )
            report = build_ladder_parity_report(
                step_traces, step_sim_runs, title=args.title, rules=rules
            )
            attached_trace_path = None

        json_path, md_path = write_parity_artifacts(report, args.out_dir, api_key=args.api_key)
        html_written: Path | None = None
        if args.html_out is not None:
            html_written = write_parity_html(
                json_path,
                args.html_out,
                trace_path=attached_trace_path,
                title=args.title,
                api_key=args.api_key,
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    rendered = render_parity_markdown(report, api_key=args.api_key)
    footer = (
        f"\nparity json written to: {json_path}"
        f"\nparity markdown written to: {md_path}\n"
    )
    if html_written is not None:
        footer += f"parity dashboard written to: {html_written}\n"
    sys.stdout.write(_redact_api_key(rendered.rstrip("\n") + footer, args.api_key))
    return EXIT_OK if report.passed else EXIT_SLO_REGRESSION


def _parity_rules_from_args(args: argparse.Namespace) -> ParityRules:
    return ParityRules(
        max_makespan_err_pct=args.max_makespan_err_pct,
        max_ttft_p50_err_pct=args.max_ttft_p50_err_pct,
        max_ttft_p95_err_pct=args.max_ttft_p95_err_pct,
        max_tpot_p50_err_pct=args.max_tpot_p50_err_pct,
        max_e2e_p95_err_pct=args.max_e2e_p95_err_pct,
        max_throughput_err_pct=args.max_throughput_err_pct,
    )


def _cmd_parity_ladder(args: argparse.Namespace) -> int:
    rules = _parity_rules_from_args(args)
    try:
        traces = load_ladder_traces(args.manifest)
        step_sim_runs = {}
        for concurrency, trace in sorted(traces.items()):
            sim_requests = trace_to_sim_requests(
                trace, default_prefix_tokens=args.default_prefix_tokens
            )
            step_sim_runs[concurrency] = run_llm_server_replay(
                sim_requests,
                llm_server_dir=args.llm_server_dir,
                profile=args.profile,
                max_batch_size=args.max_batch,
                prefill_chunk_size=args.prefill_chunk,
                max_num_batched_tokens=args.max_batched_tokens,
                kv_blocks=args.kv_blocks,
                block_size=args.block_size,
            )
        report = build_ladder_parity_report(
            traces, step_sim_runs, title=args.title, rules=rules
        )
        json_path, md_path = write_parity_artifacts(report, args.out_dir, api_key=args.api_key)
        html_written: Path | None = None
        if args.html_out is not None:
            html_written = write_parity_html(
                json_path,
                args.html_out,
                title=args.title,
                api_key=args.api_key,
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    rendered = render_parity_markdown(report, api_key=args.api_key)
    footer = (
        f"\nparity json written to: {json_path}"
        f"\nparity markdown written to: {md_path}\n"
    )
    if html_written is not None:
        footer += f"parity dashboard written to: {html_written}\n"
    sys.stdout.write(_redact_api_key(rendered.rstrip("\n") + footer, args.api_key))
    return EXIT_OK if report.passed else EXIT_SLO_REGRESSION


def _parse_base_cost_args(args: argparse.Namespace) -> dict[str, float]:
    if (args.base_cost is None) == (args.base_cost_json is None):
        raise ValueError(
            "specify exactly one of --base-cost <file.json> or --base-cost-json <json>"
        )
    raw = (
        Path(args.base_cost).read_text(encoding="utf-8")
        if args.base_cost is not None
        else args.base_cost_json
    )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid base cost JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("base cost must be a JSON object")
    return parsed


def _parse_holdout_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError("--holdout must not be empty")
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token or not token.isascii() or not token.isdigit():
            raise ValueError(f"invalid holdout concurrency value: {part!r}")
        value = int(token)
        if value <= 0:
            raise ValueError(f"holdout concurrency must be positive, got {value}")
        values.append(value)
    return values


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rules = _parity_rules_from_args(args)
    try:
        base_cost = _parse_base_cost_args(args)
        holdout = _parse_holdout_arg(args.holdout)
        traces = load_ladder_traces(args.manifest)
        report = calibrate_cost_model(
            traces,
            llm_server_dir=args.llm_server_dir,
            base_profile=args.base_profile,
            base_cost=base_cost,
            calibrated_profile_id=args.calibrated_profile_id,
            holdout_concurrencies=holdout,
            tunable_params=args.tunable_param or DEFAULT_TUNABLE_PARAMS,
            objective_metrics=args.objective_metric or DEFAULT_OBJECTIVE_METRICS,
            max_evaluations=args.max_evaluations,
            max_batch_size=args.max_batch,
            prefill_chunk_size=args.prefill_chunk,
            max_num_batched_tokens=args.max_batched_tokens,
            kv_blocks=args.kv_blocks,
            block_size=args.block_size,
            rules=rules,
            title=args.title,
        )
        json_path, md_path = write_calibration_artifacts(
            report, args.out_dir, api_key=args.api_key
        )
        html_written: Path | None = None
        if args.html_out is not None:
            html_written = write_calibration_html(
                json_path,
                args.html_out,
                title=args.title,
                api_key=args.api_key,
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _fail(_redact_api_key(_single_line(str(exc)), args.api_key))

    rendered = render_calibration_markdown(report, api_key=args.api_key)
    footer = (
        f"\ncalibration json written to: {json_path}"
        f"\ncalibration markdown written to: {md_path}\n"
    )
    if html_written is not None:
        footer += f"calibration dashboard written to: {html_written}\n"
    sys.stdout.write(_redact_api_key(rendered.rstrip("\n") + footer, args.api_key))
    return EXIT_OK if report.passed else EXIT_SLO_REGRESSION


# --------------------------------------------------------------------------- report / ci-gate


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        raw_payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if isinstance(raw_payload, dict) and detect_calibration_report(raw_payload):
            if args.trace is not None:
                raise ValueError("--trace is only supported when --input is a parity report")
            written = write_calibration_html(
                args.input,
                args.out,
                title=args.title,
                api_key=args.api_key,
            )
        elif isinstance(raw_payload, dict) and detect_prefix_ab_report(raw_payload):
            if args.trace is not None:
                raise ValueError("--trace is only supported when --input is a parity report")
            written = write_prefix_ab_html(
                args.input,
                args.out,
                title=args.title,
                api_key=args.api_key,
            )
        elif isinstance(raw_payload, dict) and detect_parity_report(raw_payload):
            written = write_parity_html(
                args.input,
                args.out,
                trace_path=args.trace,
                title=args.title,
                api_key=args.api_key,
            )
        else:
            if args.trace is not None:
                raise ValueError("--trace is only supported when --input is a parity report")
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
