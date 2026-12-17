"""Closed-loop llm_server cost model calibrator with holdout validation (V8B)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from infer_bench.schemas import (
    BenchmarkTrace,
    CalibrationMetricScore,
    CalibrationReport,
    ParityReport,
    ParityRules,
)
from infer_bench.sim_bridge import ALLOWED_COST_MODEL_KEYS

CALIBRATION_SCHEMA_VERSION = "1.0"
ALLOWED_COST_KEYS = ALLOWED_COST_MODEL_KEYS
DEFAULT_OBJECTIVE_METRICS = (
    "output_tokens_per_sec",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "e2e_p95_ms",
)
DEFAULT_TUNABLE_PARAMS = (
    "decodeFlopsPerSecond",
    "decodeMsPerRequest",
    "decodeBaseMs",
    "prefillBaseMs",
    "prefillMsPerToken",
    "stepOverheadMs",
)


def split_fit_holdout_concurrencies(
    concurrencies: Sequence[int],
    *,
    holdout_concurrencies: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Split sorted ladder concurrencies into disjoint fit and holdout subsets."""
    raise NotImplementedError("V8B split_fit_holdout_concurrencies not implemented yet")


def score_parity_report(
    parity: ParityReport,
    *,
    concurrencies: Sequence[int] | None = None,
    objective_metrics: Sequence[str] = DEFAULT_OBJECTIVE_METRICS,
) -> CalibrationMetricScore:
    """Compute MAPE and max absolute percentage error across selected ladder concurrencies."""
    raise NotImplementedError("V8B score_parity_report not implemented yet")


def render_ts_cost_profile_snippet(
    profile_id: str,
    label: str,
    cost: Mapping[str, float],
    *,
    provenance_device: str = "Local measured device",
    provenance_model: str = "Measured model",
    provenance_runtime: str = "llama-server",
    provenance_source: str = "reports/v8_calibration/calibration.md",
    limitations: Sequence[str] = (),
) -> str:
    """Render a TypeScript CostProfile literal snippet suitable for llm_server cost-profiles.ts."""
    raise NotImplementedError("V8B render_ts_cost_profile_snippet not implemented yet")


def calibrate_cost_model(
    step_traces: Mapping[int, BenchmarkTrace],
    *,
    llm_server_dir: str | Path,
    base_profile: str = "measured-m5-q4-0.5b",
    base_cost: Mapping[str, float],
    calibrated_profile_id: str = "calibrated-v8",
    holdout_concurrencies: Sequence[int] | None = None,
    tunable_params: Sequence[str] = DEFAULT_TUNABLE_PARAMS,
    objective_metrics: Sequence[str] = DEFAULT_OBJECTIVE_METRICS,
    max_evaluations: int = 40,
    max_batch_size: int = 8,
    prefill_chunk_size: int = 512,
    max_num_batched_tokens: int = 4096,
    kv_blocks: int = 2048,
    block_size: int = 16,
    rules: ParityRules | None = None,
    title: str | None = None,
    replay_cmd: Sequence[str] | None = None,
    timeout_s: float = 60.0,
) -> CalibrationReport:
    """Fit llm_server cost parameters strictly on fit_concurrencies and verify on holdout."""
    raise NotImplementedError("V8B calibrate_cost_model not implemented yet")


def render_calibration_markdown(
    report: CalibrationReport,
    *,
    api_key: str | None = None,
) -> str:
    """Render a human-readable Markdown summary of a CalibrationReport."""
    raise NotImplementedError("V8B render_calibration_markdown not implemented yet")


def write_calibration_artifacts(
    report: CalibrationReport,
    out_dir: str | Path,
    *,
    api_key: str | None = None,
) -> tuple[Path, Path]:
    """Write calibration.json and calibration.md to out_dir with secret redaction."""
    raise NotImplementedError("V8B write_calibration_artifacts not implemented yet")
