"""Matrix benchmark suite runner and Markdown/JSON report generator (V4)."""

from __future__ import annotations

from pathlib import Path

from infer_bench.schemas import BenchmarkReport, SuiteConfig, SuiteReport


def load_suite(path: str | Path) -> SuiteConfig:
    """Load and validate a suite YAML file, resolving relative case paths."""
    raise NotImplementedError("V4: implement load_suite")


def aggregate_median_report(reports: list[BenchmarkReport]) -> BenchmarkReport:
    """Compute a field-wise median BenchmarkReport from non-empty measured rounds."""
    raise NotImplementedError("V4: implement aggregate_median_report")


def run_suite(
    config: SuiteConfig,
    *,
    out_dir: str | Path,
    target_url: str | None = None,
    api_key: str | None = None,
) -> SuiteReport:
    """Execute all (case, engine) cells, evaluate SLO gates, and write artifacts."""
    raise NotImplementedError("V4: implement run_suite")


def render_suite_markdown(report: SuiteReport) -> str:
    """Render a human-readable Markdown scoreboard for a SuiteReport."""
    raise NotImplementedError("V4: implement render_suite_markdown")
