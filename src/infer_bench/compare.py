"""SLO regression comparator (T03)."""

from __future__ import annotations

from infer_bench.schemas import BenchmarkReport, CompareResult, CompareRules


def compare_reports(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    rules: CompareRules,
) -> CompareResult:
    raise NotImplementedError("T03: implement compare_reports")
