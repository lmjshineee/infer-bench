"""One-command concurrency ladder trace collector and prefix cache A/B runner (V8A)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from infer_bench.real_target import LlamaServerConfig
from infer_bench.schemas import (
    BenchmarkTrace,
    DatasetSample,
    LadderManifest,
    PrefixCacheComparison,
    ScenarioConfig,
)

LADDER_SCHEMA_VERSION = "1.0"


def parse_ladder_concurrencies(raw: str | Sequence[int]) -> list[int]:
    """Parse, validate, and ascending-sort a non-empty list of unique positive concurrencies."""
    raise NotImplementedError("V8A parse_ladder_concurrencies not implemented yet")


def write_ladder_manifest(
    manifest: LadderManifest,
    out_path: str | Path,
    *,
    api_key: str | None = None,
) -> Path:
    """Persist a LadderManifest JSON file with parent creation and optional api_key redaction."""
    raise NotImplementedError("V8A write_ladder_manifest not implemented yet")


def load_ladder_manifest(path: str | Path) -> LadderManifest:
    """Load and validate a LadderManifest JSON file from disk."""
    raise NotImplementedError("V8A load_ladder_manifest not implemented yet")


def load_ladder_traces(manifest_path: str | Path) -> dict[int, BenchmarkTrace]:
    """Load every step BenchmarkTrace referenced by a LadderManifest keyed by concurrency."""
    raise NotImplementedError("V8A load_ladder_traces not implemented yet")


async def run_concurrency_ladder(
    scenario: ScenarioConfig,
    concurrencies: str | Sequence[int],
    out_dir: str | Path,
    *,
    target_url: str | None = None,
    llama_config: LlamaServerConfig | None = None,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    cache_prompt: bool | None = None,
    ttft_mode: str = "first_non_empty",
    dataset_path: str | None = None,
) -> LadderManifest:
    """Collect real BenchmarkTrace and BenchmarkReport artifacts across ascending concurrencies."""
    raise NotImplementedError("V8A run_concurrency_ladder not implemented yet")


async def run_prefix_cache_ab(
    scenario: ScenarioConfig,
    out_dir: str | Path,
    *,
    target_url: str | None = None,
    llama_config: LlamaServerConfig | None = None,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    ttft_mode: str = "first_non_empty",
    dataset_path: str | None = None,
) -> PrefixCacheComparison:
    """Run paired cache_prompt=False vs cache_prompt=True benchmarks and quantify TTFT speedup."""
    raise NotImplementedError("V8A run_prefix_cache_ab not implemented yet")
