"""Unit tests for V6B dataset loader, sampler, and reasoning split helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from infer_bench.dataset import (
    classify_length_bucket,
    extract_reasoning_split,
    load_jsonl_dataset,
    sample_dataset,
)
from infer_bench.schemas import DatasetSample

pytestmark = pytest.mark.v6_dataset


def _write_jsonl(path: Path, records: list[object]) -> Path:
    lines = [record if isinstance(record, str) else json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_classify_length_bucket_boundaries_and_validation() -> None:
    assert classify_length_bucket(0) == "short"
    assert classify_length_bucket(256) == "short"
    assert classify_length_bucket(257) == "medium"
    assert classify_length_bucket(1024) == "medium"
    assert classify_length_bucket(1025) == "long"

    for bad_len in (-1, True, False, 1.5, "12"):
        with pytest.raises(ValueError):
            classify_length_bucket(bad_len)  # type: ignore[arg-type]
    for bad_bounds in ((500, 200), (0, 200), (200, 200)):
        with pytest.raises(ValueError):
            classify_length_bucket(10, short_max=bad_bounds[0], medium_max=bad_bounds[1])
    for bad_bound in (True, 1.5):
        with pytest.raises(ValueError):
            classify_length_bucket(10, short_max=bad_bound)  # type: ignore[arg-type]


def test_load_jsonl_dataset_parses_all_formats_and_summarizes(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            {
                "id": "oa-1",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Explain "},
                            {"type": "text", "text": "KV cache."},
                            {"type": "image_url", "image_url": {"url": "x"}},
                        ],
                    },
                ],
            },
            "",
            "   ",
            {
                "id": "sg-2",
                "conversations": [
                    {"from": "system", "value": "Helpful assistant"},
                    {"from": "human", "value": "M" * 400},
                ],
            },
            {"id": "", "prompt": "L" * 1200, "system": "Plain system"},
            {"messages": [{"role": "user", "content": "hi"}]},
        ],
    )

    samples, summary = load_jsonl_dataset(path)

    assert [s.sample_id for s in samples] == ["oa-1", "sg-2", "line-5", "line-6"]
    assert samples[0].prompt == "Explain KV cache."
    assert samples[0].system_prompt == "Be terse."
    assert samples[0].source_format == "openai"
    assert samples[0].bucket == "short"
    assert samples[1].source_format == "sharegpt"
    assert samples[1].system_prompt == "Helpful assistant"
    assert samples[1].bucket == "medium"
    assert samples[2].source_format == "prompt"
    assert samples[2].system_prompt == "Plain system"
    assert samples[2].bucket == "long"
    assert samples[3].sample_id == "line-6"
    assert samples[3].system_prompt is None

    assert summary.total_lines == 4
    assert summary.valid_samples == 4
    assert summary.skipped_lines == 0
    assert summary.bucket_counts == {"short": 2, "medium": 1, "long": 1}
    assert summary.mean_prompt_chars == pytest.approx(
        sum(s.char_len for s in samples) / len(samples)
    )


def test_load_jsonl_dataset_strict_and_permissive_error_handling(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            {"prompt": "ok"},
            "{not valid json",
        ],
    )
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl_dataset(path, skip_invalid=False)

    for bad_record in (
        "[]",
        "123",
        json.dumps({"unknown": 1}),
        json.dumps({"messages": []}),
        json.dumps({"messages": [{"role": "user", "content": "   "}]}),
        json.dumps({"conversations": [{"from": "system", "value": "only system"}]}),
        json.dumps({"prompt": ""}),
        json.dumps({"prompt": "   "}),
    ):
        bad_path = _write_jsonl(tmp_path / "one_bad.jsonl", [{"prompt": "ok"}, bad_record])
        with pytest.raises(ValueError, match="line 2"):
            load_jsonl_dataset(bad_path)
        samples, summary = load_jsonl_dataset(bad_path, skip_invalid=True)
        assert len(samples) == 1
        assert summary.skipped_lines == 1
        assert summary.valid_samples == 1


def test_load_jsonl_dataset_fail_closed_when_no_valid_samples(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl_dataset(empty_path)

    bad_only = _write_jsonl(tmp_path / "bad_only.jsonl", ["{broken", "{}"])
    with pytest.raises(ValueError):
        load_jsonl_dataset(bad_only, skip_invalid=True)


def test_load_jsonl_dataset_custom_bounds_and_system_prompt_key(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "custom.jsonl",
        [{"prompt": "x" * 10, "system_prompt": "sys", "system": "ignored"}],
    )
    samples, summary = load_jsonl_dataset(path, short_max=5, medium_max=20)
    assert samples[0].bucket == "medium"
    assert samples[0].system_prompt == "sys"
    assert summary.bucket_counts == {"short": 0, "medium": 1, "long": 0}
    with pytest.raises(ValueError):
        load_jsonl_dataset(path, short_max=20, medium_max=5)


def test_sample_dataset_deterministic_no_global_rng_or_mutation() -> None:
    samples = [
        DatasetSample(
            sample_id=f"s{i}",
            prompt="x" * length,
            system_prompt=None,
            source_format="prompt",
            char_len=length,
            bucket=classify_length_bucket(length),
        )
        for i, length in enumerate((10, 300, 3300))
    ]
    snapshot = [s.to_dict() for s in samples]
    global_state = random.getstate()

    draw_a = sample_dataset(
        samples,
        count=7,
        seed=99,
        shared_prefix_ratio=0.5,
        shared_prefix="[CTX] ",
    )
    assert random.getstate() == global_state
    assert [s.to_dict() for s in samples] == snapshot

    draw_b = sample_dataset(
        samples,
        count=7,
        seed=99,
        shared_prefix_ratio=0.5,
        shared_prefix="[CTX] ",
    )
    assert [s.to_dict() for s in draw_a] == [s.to_dict() for s in draw_b]
    assert len(draw_a) == 7
    shared = [s for s in draw_a if s.prefix_group == "shared"]
    unique = [s for s in draw_a if s.prefix_group == "unique"]
    assert len(shared) == round(7 * 0.5)
    assert len(shared) + len(unique) == 7
    original_prompts = {sample.prompt for sample in samples}
    assert all(s.prompt.startswith("[CTX] ") for s in shared)
    assert all(s.prompt in original_prompts for s in unique)
    assert all(s.char_len == len(s.prompt) for s in draw_a)
    assert all(s.bucket == classify_length_bucket(s.char_len) for s in draw_a)
    for sample in draw_a:
        assert sample.sample_id in {"s0", "s1", "s2"}


def test_sample_dataset_bucket_filter_prefix_zero_and_validation() -> None:
    short = DatasetSample(sample_id="a", prompt="abc", char_len=3, bucket="short")
    long = DatasetSample(sample_id="b", prompt="z" * 2000, char_len=2000, bucket="long")
    samples = [short, long]

    filtered = sample_dataset(
        samples,
        count=3,
        seed=1,
        bucket="long",
        shared_prefix_ratio=0.0,
        shared_prefix="[CTX] ",
    )
    assert all(s.sample_id == "b" for s in filtered)
    assert all(s.prefix_group == "unique" for s in filtered)
    assert all(not s.prompt.startswith("[CTX] ") for s in filtered)

    all_shared = sample_dataset(
        samples,
        count=2,
        seed=2,
        shared_prefix_ratio=1.0,
        shared_prefix="P",
    )
    assert all(s.prefix_group == "shared" for s in all_shared)
    assert all(s.prompt.startswith("P") for s in all_shared)
    assert all(s.bucket == classify_length_bucket(len(s.prompt)) for s in all_shared)

    empty_shared_prefix = sample_dataset(samples, count=2, seed=3, shared_prefix_ratio=1.0)
    assert all(s.prefix_group == "shared" for s in empty_shared_prefix)
    assert {s.prompt for s in empty_shared_prefix}.issubset({"abc", "z" * 2000})

    for bad_count in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            sample_dataset(samples, count=bad_count)  # type: ignore[arg-type]
    for bad_ratio in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ValueError):
            sample_dataset(samples, count=1, shared_prefix_ratio=bad_ratio)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample_dataset(samples, count=1, bucket="medium")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample_dataset(samples, count=1, bucket=None, shared_prefix=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample_dataset([], count=1)
    with pytest.raises(ValueError):
        sample_dataset(samples, count=1, bucket="medium")


def test_extract_reasoning_split_handles_variants_and_garbage() -> None:
    split = extract_reasoning_split(
        [
            {"choices": [{"delta": {"reasoning_content": "Step 1. "}}]},
            {"choices": [{"delta": {"reasoning": "Step 2."}}]},
            {"choices": [{"delta": {"reasoning_content": None, "reasoning": "Step 3."}}]},
            {"choices": [{"delta": {"content": "Final "}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [{"delta": {"content": "", "reasoning_content": ""}}]},
            {"choices": [], "usage": {"completion_tokens": 4}},
            {"choices": [{"delta": {"content": None, "reasoning_content": None}}]},
            {"choices": [{"delta": None}]},
            {"choices": [None]},
            {"choices": None},
            {"no_choices": True},
            "not-a-dict",
            None,
        ]  # type: ignore[list-item]
    )
    assert split.reasoning_text == "Step 1. Step 2.Step 3."
    assert split.content_text == "Final answer"
    assert split.reasoning_chunks == 3
    assert split.content_chunks == 2
    assert split.to_dict() == {
        "reasoning_text": "Step 1. Step 2.Step 3.",
        "content_text": "Final answer",
        "reasoning_chunks": 3,
        "content_chunks": 2,
    }

    empty = extract_reasoning_split([])
    assert empty.reasoning_text == ""
    assert empty.content_text == ""
    assert empty.reasoning_chunks == 0
    assert empty.content_chunks == 0
