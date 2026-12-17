"""Offline zero-dependency HTML/SVG dashboard renderer for CalibrationReport (V8C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from infer_bench.schemas import CalibrationReport


def detect_calibration_report(payload: dict[str, Any]) -> bool:
    """Return True if a decoded JSON mapping matches the CalibrationReport contract."""
    raise NotImplementedError("V8C detect_calibration_report not implemented yet")


def load_calibration_report(path: str | Path) -> CalibrationReport:
    """Load and validate a CalibrationReport JSON file from disk."""
    raise NotImplementedError("V8C load_calibration_report not implemented yet")


def render_calibration_html(
    report: CalibrationReport,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> str:
    """Render a single-file offline HTML5 + inline SVG dashboard for Before/After calibration."""
    raise NotImplementedError("V8C render_calibration_html not implemented yet")


def write_calibration_html(
    input_path: str | Path,
    out_path: str | Path,
    *,
    title: str | None = None,
    api_key: str | None = None,
) -> Path:
    """Load a CalibrationReport JSON file and write a single-file HTML5 dashboard."""
    raise NotImplementedError("V8C write_calibration_html not implemented yet")
