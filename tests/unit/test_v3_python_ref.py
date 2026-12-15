"""Unit tests for V3 Python reference: warmup, include_usage, and extra_headers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from infer_bench.runner import (
    _extract_usage_completion_tokens,
    _MalformedChunkError,
    _request_body,
    _request_headers,
)
from infer_bench.scenario import generate_prompts, generate_warmup_prompts, load_scenario
from infer_bench.schemas import ScenarioConfig

pytestmark = pytest.mark.v3_py

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_v3_real_target_scenario_template() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "v3_real_target.yaml")
    assert scenario.name == "v3-real-target"
    assert scenario.warmup_requests == 2
    assert scenario.include_usage is True
    assert scenario.extra_headers == {
        "X-Tenant-Id": "bench-v3",
        "X-Trace-Tag": "real-target",
    }


@pytest.mark.parametrize(
    "snippet",
    [
        "warmup_requests: -1",
        "warmup_requests: true",
        "warmup_requests: 1.5",
        'include_usage: "true"',
        "include_usage: 1",
        'extra_headers: ["bad"]',
        'extra_headers:\n  "": "val"',
        "extra_headers:\n  X-Num: 123",
        'extra_headers:\n  "X-Bad\\r": "ok"',
        'extra_headers:\n  X-Bad: "line1\\nline2"',
    ],
)
def test_load_scenario_rejects_invalid_v3_fields(tmp_path: Path, snippet: str) -> None:
    path = tmp_path / "bad_v3.yaml"
    path.write_text(f"name: bad-v3\n{snippet}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenario(path)


def test_generate_warmup_prompts_is_deterministic_and_does_not_perturb_measured() -> None:
    base = ScenarioConfig(name="p", num_requests=4, warmup_requests=0, seed=99)
    with_warmup = ScenarioConfig(name="p", num_requests=4, warmup_requests=3, seed=99)

    assert generate_warmup_prompts(base) == []
    warm_a = generate_warmup_prompts(with_warmup)
    warm_b = generate_warmup_prompts(with_warmup)
    assert warm_a == warm_b
    assert len(warm_a) == 3
    assert all(prompt.startswith("warmup-") for prompt in warm_a)
    assert generate_prompts(base) == generate_prompts(with_warmup)


def test_request_headers_and_body_with_v3_options() -> None:
    headers = _request_headers(
        "sk-live",
        {"X-Tenant-Id": "t1", "authorization": "Bearer stale"},
    )
    assert headers["X-Tenant-Id"] == "t1"
    assert headers["Authorization"] == "Bearer sk-live"
    assert "authorization" not in headers

    with pytest.raises(ValueError):
        _request_headers(None, {"X-Test": "bad\nheader"})

    no_usage_body = json.loads(
        _request_body(ScenarioConfig(name="s", include_usage=False), "hello").decode("utf-8")
    )
    assert "stream_options" not in no_usage_body

    with_usage_body = json.loads(
        _request_body(ScenarioConfig(name="s", include_usage=True), "hello").decode("utf-8")
    )
    assert with_usage_body["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ({"choices": []}, None),
        ({"usage": None}, None),
        ({"usage": {}}, None),
        ({"usage": {"completion_tokens": None}}, None),
        ({"usage": {"completion_tokens": 0}}, 0),
        ({"usage": {"completion_tokens": 42}}, 42),
    ],
)
def test_extract_usage_completion_tokens_valid_cases(
    event: dict[str, Any], expected: int | None
) -> None:
    assert _extract_usage_completion_tokens(event) == expected


@pytest.mark.parametrize(
    "event",
    [
        {"usage": "bad"},
        {"usage": []},
        {"usage": {"completion_tokens": True}},
        {"usage": {"completion_tokens": 3.5}},
        {"usage": {"completion_tokens": "10"}},
        {"usage": {"completion_tokens": -1}},
    ],
)
def test_extract_usage_completion_tokens_rejects_malformed(event: dict[str, Any]) -> None:
    with pytest.raises(_MalformedChunkError):
        _extract_usage_completion_tokens(event)
