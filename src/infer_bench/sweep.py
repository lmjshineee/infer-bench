"""Concurrency ladder sweep and SLO capacity knee finder (V5)."""

from __future__ import annotations

from pathlib import Path

from infer_bench.schemas import BenchmarkReport, SweepReport, SweepSloRules


def parse_concurrencies(raw: str) -> list[int]:
    """Parse a comma-separated list of unique positive integers, sorted ascending."""
    raise NotImplementedError("V5: implement parse_concurrencies")


def evaluate_step_slo(report: BenchmarkReport, rules: SweepSloRules) -> list[str]:
    """Return all absolute SLO violations for one step report (empty list means PASS)."""
    raise NotImplementedError("V5: implement evaluate_step_slo")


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
    raise NotImplementedError("V5: implement run_sweep")


def render_sweep_markdown(report: SweepReport) -> str:
    """Render a human-readable Markdown capacity scoreboard for a SweepReport."""
    raise NotImplementedError("V5: implement render_sweep_markdown")
