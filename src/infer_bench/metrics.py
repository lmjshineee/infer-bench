"""Latency percentiles and benchmark report aggregation (T02)."""

from __future__ import annotations

from infer_bench.schemas import BenchmarkReport, LatencyStats, RequestRecord


def compute_latency_stats(values: list[float]) -> LatencyStats | None:
    raise NotImplementedError("T02: implement compute_latency_stats")


def aggregate_report(
    scenario_name: str,
    target_url: str,
    records: list[RequestRecord],
    duration_s: float,
) -> BenchmarkReport:
    raise NotImplementedError("T02: implement aggregate_report")
