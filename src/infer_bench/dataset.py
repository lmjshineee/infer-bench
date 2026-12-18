"""Real-world JSONL prompt dataset loader, sampler, and reasoning split helpers (V6B)."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from infer_bench.schemas import DatasetSample, DatasetSummary, ReasoningSplit

LengthBucket = Literal["short", "medium", "long"]

_VALID_BUCKETS = ("short", "medium", "long")


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return value


def classify_length_bucket(
    char_len: int,
    *,
    short_max: int = 256,
    medium_max: int = 1024,
) -> LengthBucket:
    """Classify prompt character length into short, medium, or long."""
    length = _require_int(char_len, "char_len")
    short_bound = _require_int(short_max, "short_max")
    medium_bound = _require_int(medium_max, "medium_max")
    if length < 0:
        raise ValueError(f"char_len must be non-negative, got {length}")
    if not 0 < short_bound < medium_bound:
        raise ValueError(
            f"expected 0 < short_max < medium_max, got {short_bound} and {medium_bound}"
        )
    if length <= short_bound:
        return "short"
    if length <= medium_bound:
        return "medium"
    return "long"


def _text_from_content(content: object) -> str:
    """Extract plain text from string content or multimodal text blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            block_type = block.get("type")
            text = block.get("text")
            if block_type == "text" and isinstance(text, str):
                parts.append(text)
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def _first_non_empty(text: str) -> str | None:
    return text if text.strip() else None


def _parse_openai(record: dict[str, Any]) -> tuple[str | None, str]:
    messages_raw = record.get("messages")
    if not isinstance(messages_raw, list):
        raise ValueError("messages must be a list")
    system_prompt: str | None = None
    for message in messages_raw:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "system":
            text = _first_non_empty(_text_from_content(message.get("content")))
            if text is not None:
                system_prompt = text
                break
    for message in messages_raw:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _first_non_empty(_text_from_content(message.get("content")))
        if text is not None:
            return system_prompt, text
    raise ValueError("missing non-empty user prompt in OpenAI messages")


def _parse_sharegpt(record: dict[str, Any]) -> tuple[str | None, str]:
    conversations_raw = record.get("conversations")
    if not isinstance(conversations_raw, list):
        raise ValueError("conversations must be a list")
    system_prompt: str | None = None
    prompt: str | None = None
    for turn in conversations_raw:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from")
        value = turn.get("value")
        if not isinstance(value, str):
            continue
        if role == "system" and system_prompt is None:
            system_prompt = _first_non_empty(value)
        elif role in ("human", "user") and prompt is None:
            prompt = _first_non_empty(value)
    if prompt is None:
        raise ValueError("missing non-empty user prompt in ShareGPT conversations")
    return system_prompt, prompt


def _parse_prompt(record: dict[str, Any]) -> tuple[str | None, str]:
    prompt_raw = record.get("prompt")
    if not isinstance(prompt_raw, str) or not prompt_raw.strip():
        raise ValueError("prompt must be a non-empty string")
    system_prompt: str | None = None
    for key in ("system_prompt", "system"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            system_prompt = value
            break
    return system_prompt, prompt_raw


def _parse_record(record: object) -> tuple[str | None, str, str]:
    if not isinstance(record, dict):
        raise ValueError(f"record must be a JSON object, got {type(record).__name__}")
    if "messages" in record:
        system_prompt, prompt = _parse_openai(record)
        return system_prompt, prompt, "openai"
    if "conversations" in record:
        system_prompt, prompt = _parse_sharegpt(record)
        return system_prompt, prompt, "sharegpt"
    if "prompt" in record:
        system_prompt, prompt = _parse_prompt(record)
        return system_prompt, prompt, "prompt"
    raise ValueError("unknown record format: expected messages, conversations, or prompt")


def _record_sample_id(record: dict[str, Any], line_no: int) -> str:
    raw_id = record.get("id")
    if raw_id is not None and not isinstance(raw_id, bool):
        text = raw_id.strip() if isinstance(raw_id, str) else str(raw_id).strip()
        if text:
            return text
    return f"line-{line_no}"


def load_jsonl_dataset(
    path: str | Path,
    *,
    short_max: int = 256,
    medium_max: int = 1024,
    skip_invalid: bool = False,
) -> tuple[list[DatasetSample], DatasetSummary]:
    """Load OpenAI, ShareGPT, or plain-prompt JSONL records into DatasetSamples."""
    classify_length_bucket(0, short_max=short_max, medium_max=medium_max)
    file_path = Path(path)
    samples: list[DatasetSample] = []
    skipped = 0
    total_lines = 0

    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"malformed JSON: {exc.msg}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"record must be a JSON object, got {type(record).__name__}")
                system_prompt, prompt, source_format = _parse_record(record)
            except ValueError as exc:
                if not skip_invalid:
                    raise ValueError(f"{file_path}: line {line_no}: {exc}") from exc
                skipped += 1
                continue
            char_len = len(prompt)
            bucket = classify_length_bucket(char_len, short_max=short_max, medium_max=medium_max)
            samples.append(
                DatasetSample(
                    sample_id=_record_sample_id(record, line_no),
                    prompt=prompt,
                    system_prompt=system_prompt,
                    source_format=source_format,
                    char_len=char_len,
                    bucket=bucket,
                    prefix_group=None,
                )
            )

    if not samples:
        raise ValueError(f"{file_path}: no valid samples loaded (fail-closed)")

    bucket_counts = {name: 0 for name in _VALID_BUCKETS}
    for sample in samples:
        bucket_counts[sample.bucket] += 1
    summary = DatasetSummary(
        total_lines=total_lines,
        valid_samples=len(samples),
        skipped_lines=skipped,
        bucket_counts=bucket_counts,
        mean_prompt_chars=sum(sample.char_len for sample in samples) / len(samples),
    )
    return samples, summary


def sample_dataset(
    samples: Sequence[DatasetSample],
    *,
    count: int,
    seed: int = 42,
    bucket: LengthBucket | None = None,
    shared_prefix_ratio: float = 0.0,
    shared_prefix: str = "",
    short_max: int = 256,
    medium_max: int = 1024,
) -> list[DatasetSample]:
    """Deterministically sample prompts with optional bucket filter and shared prefix."""
    classify_length_bucket(0, short_max=short_max, medium_max=medium_max)
    total = _require_int(count, "count")
    if total < 1:
        raise ValueError(f"count must be >= 1, got {total}")
    if bucket is not None and bucket not in _VALID_BUCKETS:
        raise ValueError(f"bucket must be one of None, {_VALID_BUCKETS}, got {bucket!r}")
    if isinstance(shared_prefix_ratio, bool) or not isinstance(shared_prefix_ratio, (int, float)):
        raise ValueError(f"shared_prefix_ratio must be a number, got {shared_prefix_ratio!r}")
    ratio = float(shared_prefix_ratio)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"shared_prefix_ratio must be finite and within [0, 1], got {ratio!r}")
    if not isinstance(shared_prefix, str):
        raise ValueError(f"shared_prefix must be a string, got {type(shared_prefix).__name__}")

    pool = [sample for sample in samples if bucket is None or sample.bucket == bucket]
    if not pool:
        raise ValueError("no samples available after bucket filtering")

    rng = random.Random(seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    chosen = [shuffled[index % len(shuffled)] for index in range(total)]
    shared_count = round(total * ratio)
    shared_positions = set(rng.sample(range(total), shared_count))

    result: list[DatasetSample] = []
    for index, sample in enumerate(chosen):
        is_shared = index in shared_positions
        if is_shared and shared_prefix:
            prompt = shared_prefix + sample.prompt
            char_len = len(prompt)
            sample_bucket = classify_length_bucket(
                char_len, short_max=short_max, medium_max=medium_max
            )
        else:
            prompt = sample.prompt
            char_len = len(prompt)
            sample_bucket = sample.bucket
        result.append(
            DatasetSample(
                sample_id=sample.sample_id,
                prompt=prompt,
                system_prompt=sample.system_prompt,
                source_format=sample.source_format,
                char_len=char_len,
                bucket=sample_bucket,
                prefix_group="shared" if is_shared else "unique",
            )
        )
    return result


def extract_reasoning_split(chunks: Iterable[dict[str, Any]]) -> ReasoningSplit:
    """Split OpenAI-compatible SSE chunk deltas into reasoning_content and content."""
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    reasoning_chunks = 0
    content_chunks = 0

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        choices = chunk.get("choices")
        if not isinstance(choices, (list, tuple)) or not choices:
            continue
        first = choices[0]
        if not isinstance(first, dict):
            continue
        delta = first.get("delta")
        if not isinstance(delta, dict):
            continue

        reasoning = delta.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
            reasoning_chunks += 1

        content = delta.get("content")
        if isinstance(content, str) and content:
            content_parts.append(content)
            content_chunks += 1

    return ReasoningSplit(
        reasoning_text="".join(reasoning_parts),
        content_text="".join(content_parts),
        reasoning_chunks=reasoning_chunks,
        content_chunks=content_chunks,
    )
