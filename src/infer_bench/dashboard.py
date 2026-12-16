"""Offline zero-dependency HTML/SVG dashboard renderer (V6A)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from infer_bench.schemas import BenchmarkReport, SuiteReport, SweepReport

ReportKind = Literal["run", "suite", "sweep"]
AnyReport = BenchmarkReport | SuiteReport | SweepReport


def detect_report_kind(payload: dict[str, Any]) -> ReportKind:
    """Detect whether a decoded JSON report dict is a run, suite, or sweep report."""
    raise NotImplementedError("V6A dashboard detect_report_kind not yet implemented")


def load_report_artifact(path: str | Path) -> tuple[ReportKind, AnyReport]:
    """Load and parse a run, suite, or sweep JSON artifact from disk."""
    raise NotImplementedError("V6A dashboard load_report_artifact not yet implemented")


def render_dashboard_html(
    report: AnyReport,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a self-contained offline HTML5 + inline SVG report document."""
    raise NotImplementedError("V6A dashboard render_dashboard_html not yet implemented")


def write_dashboard_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a report JSON artifact and write its standalone HTML dashboard."""
    raise NotImplementedError("V6A dashboard write_dashboard_html not yet implemented")
