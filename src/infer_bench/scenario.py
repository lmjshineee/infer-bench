"""Scenario YAML loader and deterministic prompt generator (T02)."""

from __future__ import annotations

from pathlib import Path

from infer_bench.schemas import ScenarioConfig


def load_scenario(path: str | Path) -> ScenarioConfig:
    raise NotImplementedError("T02: implement load_scenario")


def generate_prompts(scenario: ScenarioConfig) -> list[str]:
    raise NotImplementedError("T02: implement generate_prompts")
