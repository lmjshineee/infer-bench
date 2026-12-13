"""Async OpenAI-compatible SSE load runner (T02)."""

from __future__ import annotations

from infer_bench.schemas import BenchmarkReport, ScenarioConfig


async def run_benchmark(
    scenario: ScenarioConfig,
    target_url: str,
    api_key: str | None = None,
) -> BenchmarkReport:
    raise NotImplementedError("T02: implement run_benchmark")
