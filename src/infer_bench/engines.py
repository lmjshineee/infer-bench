"""Multi-engine discovery and subprocess dispatcher contract (V2A)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from infer_bench.schemas import BenchmarkReport, EngineInfo, MockConfig

RUN_ENGINES: tuple[str, ...] = ("python", "rust", "cpp")
RUN_ENGINE_CHOICES: tuple[str, ...] = ("python", "rust", "cpp", "auto")
MOCK_ENGINES: tuple[str, ...] = ("python", "rust")
MOCK_ENGINE_CHOICES: tuple[str, ...] = ("python", "rust", "auto")

AUTO_RUN_ORDER: tuple[str, ...] = ("rust", "cpp", "python")
AUTO_MOCK_ORDER: tuple[str, ...] = ("rust", "python")

ENV_BIN_VARS: dict[str, str] = {
    "rust": "INFER_BENCH_RUST_BIN",
    "cpp": "INFER_BENCH_CPP_BIN",
}

BUILD_HINTS: dict[str, str] = {
    "rust": "cargo build --release --manifest-path engines/rust/Cargo.toml",
    "cpp": "make -C engines/cpp",
}


class EngineUnavailableError(RuntimeError):
    """Raised when a requested engine binary is missing or incompatible with the mode."""


class EngineExecutionError(RuntimeError):
    """Raised when an external engine subprocess fails or produces an invalid report."""


def discover_engine(
    name: str,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    engine_bin: str | Path | None = None,
) -> EngineInfo:
    """Discover availability and executable path for one engine."""
    raise NotImplementedError("V2A: implement discover_engine")


def discover_engines(
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> list[EngineInfo]:
    """Discover all known engines in canonical order (python, rust, cpp)."""
    raise NotImplementedError("V2A: implement discover_engines")


def resolve_engine(
    choice: str,
    *,
    mode: str = "run",
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    engine_bin: str | Path | None = None,
    require_fault_injection: bool = False,
) -> EngineInfo:
    """Resolve an explicit or 'auto' engine choice for 'run' or 'mock' mode."""
    raise NotImplementedError("V2A: implement resolve_engine")


def build_run_command(
    engine: EngineInfo,
    *,
    scenario_path: str | Path,
    target_url: str,
    out_path: str | Path,
    api_key: str | None = None,
) -> list[str]:
    """Build subprocess argv for an external 'run' engine."""
    raise NotImplementedError("V2A: implement build_run_command")


def run_with_engine(
    engine: EngineInfo,
    *,
    scenario_path: str | Path,
    target_url: str,
    out_path: str | Path,
    api_key: str | None = None,
) -> BenchmarkReport:
    """Execute a benchmark using the resolved engine and return a validated BenchmarkReport."""
    raise NotImplementedError("V2A: implement run_with_engine")


def build_mock_command(engine: EngineInfo, config: MockConfig) -> list[str]:
    """Build subprocess argv for an external 'mock' engine."""
    raise NotImplementedError("V2A: implement build_mock_command")


def serve_mock_subprocess(engine: EngineInfo, config: MockConfig) -> int:
    """Run an external mock server subprocess until interrupted and return its exit code."""
    raise NotImplementedError("V2A: implement serve_mock_subprocess")
