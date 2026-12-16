"""Real-world JSONL prompt dataset loader, sampler, and reasoning split helpers (V6B)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from infer_bench.schemas import DatasetSample, DatasetSummary, ReasoningSplit

LengthBucket = Literal["short", "medium", "long"]


def classify_length_bucket(
    char_len: int,
    *,
    short_max: int = 256,
    medium_max: int = 1024,
) -> LengthBucket:
    """Classify prompt character length into short, medium, or long."""
    raise NotImplementedError("V6B dataset classify_length_bucket not yet implemented")


def load_jsonl_dataset(
    path: str | Path,
    *,
    short_max: int = 256,
    medium_max: int = 1024,
    skip_invalid: bool = False,
) -> tuple[list[DatasetSample], DatasetSummary]:
    """Load OpenAI, ShareGPT, or plain-prompt JSONL records into DatasetSamples."""
    raise NotImplementedError("V6B dataset load_jsonl_dataset not yet implemented")


def sample_dataset(
    samples: Sequence[DatasetSample],
    *,
    count: int,
    seed: int = 42,
    bucket: LengthBucket | None = None,
    shared_prefix_ratio: float = 0.0,
    shared_prefix: str = "",
) -> list[DatasetSample]:
    """Deterministically sample prompts with optional bucket filter and shared prefix."""
    raise NotImplementedError("V6B dataset sample_dataset not yet implemented")


def extract_reasoning_split(chunks: Iterable[dict[str, Any]]) -> ReasoningSplit:
    """Split OpenAI-compatible SSE chunk deltas into reasoning_content and content."""
    raise NotImplementedError("V6B dataset extract_reasoning_split not yet implemented")
