"""Scenario YAML loader and deterministic prompt generator (T02)."""

from __future__ import annotations

import math
import random
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from infer_bench.schemas import ScenarioConfig

# Shared-prefix contract (T02): the shared block is always at least this long so that a
# prefix-cache mock (``MockConfig.prefix_len`` default 64) can actually hit on it.
MIN_SHARED_PREFIX_CHARS = 64

_PROMPT_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"

_KNOWN_FIELDS = frozenset(item.name for item in fields(ScenarioConfig))


# --------------------------------------------------------------------------- validation


def _as_int(key: str, value: Any) -> int:
    # bool is an int subclass; a YAML `true` must never be accepted as a request count.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"scenario field '{key}' must be an integer, got {value!r}")
    return value


def _as_float(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"scenario field '{key}' must be a number, got {value!r}")
    return float(value)


def _as_str(key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"scenario field '{key}' must be a non-empty string, got {value!r}")
    return value


def _int_field(data: dict[str, Any], key: str, default: int) -> int:
    return default if key not in data else _as_int(key, data[key])


def _float_field(data: dict[str, Any], key: str, default: float) -> float:
    return default if key not in data else _as_float(key, data[key])


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Read and validate a scenario YAML file.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: the YAML is not a mapping, contains unknown keys, has a wrong value
            type, or violates a documented invariant (see ``_validate``).
    """
    scenario_path = Path(path)
    raw = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"scenario file must contain a YAML mapping: {scenario_path}")

    unknown = sorted(str(key) for key in raw if key not in _KNOWN_FIELDS)
    if unknown:
        raise ValueError(
            f"scenario file {scenario_path} has unknown field(s): {', '.join(unknown)}"
        )

    if "name" not in raw:
        raise ValueError(f"scenario file {scenario_path} is missing required field 'name'")

    defaults = ScenarioConfig(name="")
    arrival_rate_raw = raw.get("arrival_rate_rps")
    scenario = ScenarioConfig(
        name=_as_str("name", raw["name"]),
        model=_as_str("model", raw.get("model", defaults.model)),
        num_requests=_int_field(raw, "num_requests", defaults.num_requests),
        max_concurrency=_int_field(raw, "max_concurrency", defaults.max_concurrency),
        arrival_rate_rps=(
            None if arrival_rate_raw is None else _as_float("arrival_rate_rps", arrival_rate_raw)
        ),
        prompt_chars=_int_field(raw, "prompt_chars", defaults.prompt_chars),
        shared_prefix_ratio=_float_field(raw, "shared_prefix_ratio", defaults.shared_prefix_ratio),
        max_tokens=_int_field(raw, "max_tokens", defaults.max_tokens),
        timeout_s=_float_field(raw, "timeout_s", defaults.timeout_s),
        seed=_int_field(raw, "seed", defaults.seed),
    )
    _validate(scenario)
    return scenario


def _validate(scenario: ScenarioConfig) -> None:
    if scenario.num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {scenario.num_requests}")
    if scenario.max_concurrency <= 0:
        raise ValueError(f"max_concurrency must be > 0, got {scenario.max_concurrency}")
    if not 0.0 <= scenario.shared_prefix_ratio <= 1.0:
        raise ValueError(
            f"shared_prefix_ratio must be within [0.0, 1.0], got {scenario.shared_prefix_ratio}"
        )
    if scenario.prompt_chars <= 0:
        raise ValueError(f"prompt_chars must be > 0, got {scenario.prompt_chars}")
    if scenario.max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {scenario.max_tokens}")
    if scenario.timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {scenario.timeout_s}")
    if scenario.arrival_rate_rps is not None and scenario.arrival_rate_rps <= 0:
        raise ValueError(
            f"arrival_rate_rps must be > 0 when set, got {scenario.arrival_rate_rps}"
        )


# --------------------------------------------------------------------------- prompts


def _random_text(rng: random.Random, length: int) -> str:
    if length <= 0:
        return ""
    return "".join(rng.choices(_PROMPT_ALPHABET, k=length))


def generate_prompts(scenario: ScenarioConfig) -> list[str]:
    """Build ``num_requests`` prompts deterministically from ``scenario.seed``.

    Layout per prompt: ``<prefix><random tail>``.,

    * The first ``ceil(num_requests * shared_prefix_ratio)`` prompts share one identical
      random prefix of at least ``MIN_SHARED_PREFIX_CHARS`` (64) characters, i.e. the
      ratio is covered exactly or slightly over-sampled -- never under-sampled.
    * Remaining prompts start with an index-tagged, therefore collision-free, unique
      prefix so their first 64 characters never match each other or the shared block.
    * Total length is ``max(prompt_chars, MIN_SHARED_PREFIX_CHARS)``; a scenario that
      asks for fewer than 64 characters still gets a 64-character shared block, because
      the prefix contract wins over the approximate length target.
    * Repeated calls with the same ``ScenarioConfig`` return identical lists.
    """
    if scenario.num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {scenario.num_requests}")
    if not 0.0 <= scenario.shared_prefix_ratio <= 1.0:
        raise ValueError(
            f"shared_prefix_ratio must be within [0.0, 1.0], got {scenario.shared_prefix_ratio}"
        )

    rng = random.Random(scenario.seed)
    total_chars = max(scenario.prompt_chars, MIN_SHARED_PREFIX_CHARS)
    prefix_len = max(MIN_SHARED_PREFIX_CHARS, total_chars // 2)
    tail_len = total_chars - prefix_len
    shared_count = min(
        scenario.num_requests,
        max(0, math.ceil(scenario.num_requests * scenario.shared_prefix_ratio)),
    )

    shared_prefix = _random_text(rng, prefix_len)
    prompts: list[str] = []
    for index in range(scenario.num_requests):
        if index < shared_count:
            prompts.append(shared_prefix + _random_text(rng, tail_len))
        else:
            tag = f"u{index:06d}-"
            unique_prefix = tag + _random_text(rng, max(prefix_len - len(tag), 0))
            prompts.append(unique_prefix + _random_text(rng, tail_len))
    return prompts
