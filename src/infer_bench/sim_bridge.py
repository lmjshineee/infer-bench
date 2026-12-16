"""Bridge between real infer-bench traces and llm_server headless simulation (V7B)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from infer_bench.schemas import (
    BenchmarkTrace,
    ParityReport,
    ParityRules,
    SimSummarySnapshot,
)

PARITY_SCHEMA_VERSION = "1.0"


def trace_to_sim_requests(
    trace: BenchmarkTrace,
    *,
    default_prefix_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Convert successful real-trace requests into llm_server RequestSpec dicts."""
    raise NotImplementedError("V7B sim_bridge trace_to_sim_requests not yet implemented")


def run_llm_server_replay(
    requests: Sequence[Mapping[str, Any]],
    *,
    llm_server_dir: str | Path,
    profile: str = "measured-m5-q4-0.5b",
    max_batch_size: int = 8,
    prefill_chunk_size: int = 512,
    max_num_batched_tokens: int = 4096,
    kv_blocks: int = 2048,
    block_size: int = 16,
    schedulers: Sequence[str] = ("continuous-batching", "fcfs"),
    replay_cmd: Sequence[str] | None = None,
    timeout_s: float = 60.0,
) -> dict[str, SimSummarySnapshot]:
    """Replay request specs through llm_server and return validated simulated summaries."""
    raise NotImplementedError("V7B sim_bridge run_llm_server_replay not yet implemented")


def build_single_parity_report(
    trace: BenchmarkTrace,
    sim_runs: Mapping[str, SimSummarySnapshot],
    *,
    title: str | None = None,
    rules: ParityRules | None = None,
) -> ParityReport:
    """Build a single-run Real vs Sim parity report and evaluate optional parity gates."""
    raise NotImplementedError("V7B sim_bridge build_single_parity_report not yet implemented")


def build_ladder_parity_report(
    step_traces: Mapping[int, BenchmarkTrace],
    step_sim_runs: Mapping[int, Mapping[str, SimSummarySnapshot]],
    *,
    title: str | None = None,
    rules: ParityRules | None = None,
) -> ParityReport:
    """Build a concurrency-ladder Real vs Sim parity report with peak-knee comparison."""
    raise NotImplementedError("V7B sim_bridge build_ladder_parity_report not yet implemented")


def render_parity_markdown(
    report: ParityReport,
    *,
    api_key: str | None = None,
) -> str:
    """Render a human-readable Real vs Sim parity report in Markdown with secret redaction."""
    raise NotImplementedError("V7B sim_bridge render_parity_markdown not yet implemented")


def write_parity_artifacts(
    report: ParityReport,
    out_dir: str | Path,
    *,
    api_key: str | None = None,
) -> tuple[Path, Path]:
    """Write parity.json and parity.md into out_dir and return their paths."""
    raise NotImplementedError("V7B sim_bridge write_parity_artifacts not yet implemented")
