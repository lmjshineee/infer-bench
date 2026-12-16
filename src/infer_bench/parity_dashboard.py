"""Offline zero-dependency HTML/SVG dashboard renderer for Real vs Sim parity reports (V7C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from infer_bench.schemas import BenchmarkTrace, ParityReport


def detect_parity_report(payload: dict[str, Any]) -> bool:
    """Return True if a decoded JSON mapping matches the ParityReport contract."""
    raise NotImplementedError("V7C parity_dashboard detect_parity_report not yet implemented")


def load_parity_report(path: str | Path) -> ParityReport:
    """Load and validate a ParityReport JSON file from disk."""
    raise NotImplementedError("V7C parity_dashboard load_parity_report not yet implemented")


def render_parity_html(
    report: ParityReport,
    *,
    trace: BenchmarkTrace | None = None,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a standalone offline HTML5 + inline SVG Real-vs-Sim parity dashboard."""
    raise NotImplementedError("V7C parity_dashboard render_parity_html not yet implemented")


def write_parity_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    trace_path: str | Path | None = None,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a ParityReport JSON artifact and write its standalone HTML dashboard."""
    raise NotImplementedError("V7C parity_dashboard write_parity_html not yet implemented")
