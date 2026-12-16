"""CI quality gate exporters (JUnit XML + GitHub Actions Markdown) (V6C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from infer_bench.schemas import CiGateSummary


def evaluate_ci_gate(
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> CiGateSummary:
    """Evaluate a compare, suite, or sweep JSON payload into a redacted CiGateSummary."""
    raise NotImplementedError("V6C ci_gate evaluate_ci_gate not yet implemented")


def render_junit_xml(
    summary: CiGateSummary,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> str:
    """Render valid, control-char-sanitized, secret-redacted JUnit XML."""
    raise NotImplementedError("V6C ci_gate render_junit_xml not yet implemented")


def render_github_summary(
    summary: CiGateSummary,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> str:
    """Render a GitHub Actions Step Summary / PR comment Markdown report."""
    raise NotImplementedError("V6C ci_gate render_github_summary not yet implemented")


def export_ci_gate(
    input_path: str | Path,
    *,
    junit_out: str | Path | None = None,
    markdown_out: str | Path | None = None,
    api_key: str | None = None,
) -> CiGateSummary:
    """Load a report JSON artifact, evaluate CI gate, and write JUnit/Markdown files."""
    raise NotImplementedError("V6C ci_gate export_ci_gate not yet implemented")
