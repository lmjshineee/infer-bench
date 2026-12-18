"""Scenario YAML loader and deterministic prompt generator (T02)."""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from infer_bench.schemas import ScenarioConfig

# Shared-prefix contract (T02): the shared block is always at least this long so that a
# prefix-cache mock (``MockConfig.prefix_len`` default 64) can actually hit on it.
MIN_SHARED_PREFIX_CHARS = 64

_PROMPT_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
_MASK64 = 0xFFFFFFFFFFFFFFFF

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
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"scenario field '{key}' must be a finite number, got {value!r}")
    return result


def _as_str(key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"scenario field '{key}' must be a non-empty string, got {value!r}")
    return value


def _as_bool(key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"scenario field '{key}' must be a boolean, got {value!r}")
    return value


def _as_headers(key: str, value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"scenario field '{key}' must be a mapping, got {value!r}")
    validated: dict[str, str] = {}
    for header_name, header_value in value.items():
        if not isinstance(header_name, str) or not header_name.strip():
            raise ValueError(
                f"scenario field '{key}' header name must be a non-empty string, "
                f"got {header_name!r}"
            )
        if not isinstance(header_value, str):
            raise ValueError(
                f"scenario field '{key}[{header_name!r}]' must be a string, got {header_value!r}"
            )
        if (
            "\r" in header_name
            or "\n" in header_name
            or "\r" in header_value
            or "\n" in header_value
        ):
            raise ValueError(f"scenario field '{key}' must not contain CR or LF characters")
        validated[header_name] = header_value
    return validated


def _int_field(data: dict[str, Any], key: str, default: int) -> int:
    return default if key not in data else _as_int(key, data[key])


def _float_field(data: dict[str, Any], key: str, default: float) -> float:
    return default if key not in data else _as_float(key, data[key])


def _bool_field(data: dict[str, Any], key: str, default: bool) -> bool:
    return default if key not in data else _as_bool(key, data[key])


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
        warmup_requests=_int_field(raw, "warmup_requests", defaults.warmup_requests),
        include_usage=_bool_field(raw, "include_usage", defaults.include_usage),
        extra_headers=_as_headers("extra_headers", raw.get("extra_headers")),
    )
    _validate(scenario)
    return scenario


def _validate(scenario: ScenarioConfig) -> None:
    if scenario.num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {scenario.num_requests}")
    if scenario.max_concurrency <= 0:
        raise ValueError(f"max_concurrency must be > 0, got {scenario.max_concurrency}")
    if (
        not math.isfinite(scenario.shared_prefix_ratio)
        or not 0.0 <= scenario.shared_prefix_ratio <= 1.0
    ):
        raise ValueError(
            f"shared_prefix_ratio must be within [0.0, 1.0], got {scenario.shared_prefix_ratio}"
        )
    if scenario.prompt_chars <= 0:
        raise ValueError(f"prompt_chars must be > 0, got {scenario.prompt_chars}")
    if scenario.max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {scenario.max_tokens}")
    if not math.isfinite(scenario.timeout_s) or scenario.timeout_s <= 0:
        raise ValueError(f"timeout_s must be a finite number > 0, got {scenario.timeout_s}")
    if scenario.arrival_rate_rps is not None and (
        not math.isfinite(scenario.arrival_rate_rps) or scenario.arrival_rate_rps <= 0
    ):
        raise ValueError(
            "arrival_rate_rps must be a finite number > 0 when set, "
            f"got {scenario.arrival_rate_rps}"
        )
    if isinstance(scenario.warmup_requests, bool) or scenario.warmup_requests < 0:
        raise ValueError(f"warmup_requests must be >= 0, got {scenario.warmup_requests}")
    if not isinstance(scenario.include_usage, bool):
        raise ValueError(f"include_usage must be a boolean, got {scenario.include_usage!r}")
    _as_headers("extra_headers", scenario.extra_headers)


# --------------------------------------------------------------------------- prompts


class _SplitMix64:
    """Deterministic 64-bit SplitMix64 PRNG shared across Python, Rust, and C++."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK64

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def below(self, bound: int) -> int:
        if bound <= 1:
            return 0
        limit = _MASK64 - (_MASK64 % bound)
        while True:
            value = self.next_u64()
            if value < limit:
                return value % bound


def _random_text(rng: _SplitMix64, length: int) -> str:
    if length <= 0:
        return ""
    alphabet_len = len(_PROMPT_ALPHABET)
    return "".join(_PROMPT_ALPHABET[rng.below(alphabet_len)] for _ in range(length))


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

    rng = _SplitMix64(scenario.seed)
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


def generate_warmup_prompts(scenario: ScenarioConfig) -> list[str]:
    """Build deterministic warmup prompts without altering ``generate_prompts``."""
    if isinstance(scenario.warmup_requests, bool) or scenario.warmup_requests < 0:
        raise ValueError(f"warmup_requests must be >= 0, got {scenario.warmup_requests}")
    if scenario.warmup_requests == 0:
        return []
    rng = _SplitMix64((scenario.seed & _MASK64) ^ 0x5A5A5A5A)
    total_chars = max(scenario.prompt_chars, MIN_SHARED_PREFIX_CHARS)
    prompts: list[str] = []
    for index in range(scenario.warmup_requests):
        tag = f"warmup-{index:06d}-"
        prompts.append(tag + _random_text(rng, max(total_chars - len(tag), 0)))
    return prompts
