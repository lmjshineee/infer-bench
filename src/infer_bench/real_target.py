"""Real OpenAI-compatible target probe, llama-server lifecycle, and trace runner (V7A)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from infer_bench.schemas import (
    BenchmarkTrace,
    DatasetSample,
    ScenarioConfig,
    TargetInfo,
    TraceProvenance,
)

TRACE_SCHEMA_VERSION = "1.0"
TtftMode = Literal["first_non_empty", "content_only"]


@dataclass(slots=True)
class LlamaServerConfig:
    """Launch parameters for a managed local llama-server instance."""

    model_path: str | Path
    host: str = "127.0.0.1"
    port: int = 8099
    parallel: int = 8
    ctx_size: int = 16384
    gpu_layers: int = 99
    cache_prompt: bool = True
    slots: bool = True
    alias: str | None = None
    api_key: str | None = None
    executable: str = "llama-server"
    startup_timeout_s: float = 60.0


def resolve_openai_endpoint(target_url: str, suffix: str) -> str:
    """Resolve an OpenAI v1 endpoint without duplicating '/v1'."""
    raise NotImplementedError("V7A real_target resolve_openai_endpoint not yet implemented")


def resolve_server_root_endpoint(target_url: str, path: str) -> str:
    """Resolve a server root endpoint (e.g. /health or /slots), stripping trailing /v1."""
    raise NotImplementedError("V7A real_target resolve_server_root_endpoint not yet implemented")


def compute_file_sha256(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    raise NotImplementedError("V7A real_target compute_file_sha256 not yet implemented")


def build_llama_server_command(config: LlamaServerConfig) -> list[str]:
    """Build deterministic argv for launching llama-server."""
    raise NotImplementedError("V7A real_target build_llama_server_command not yet implemented")


class LlamaServerProcess:
    """Async lifecycle manager for a local llama-server subprocess."""

    def __init__(self, config: LlamaServerConfig) -> None:
        self.config = config
        self._provenance: TraceProvenance | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    @property
    def provenance(self) -> TraceProvenance | None:
        return self._provenance

    async def start(self) -> TraceProvenance:
        raise NotImplementedError("V7A real_target LlamaServerProcess.start not yet implemented")

    async def stop(self) -> None:
        raise NotImplementedError("V7A real_target LlamaServerProcess.stop not yet implemented")

    async def __aenter__(self) -> LlamaServerProcess:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()


async def probe_target(
    target_url: str,
    *,
    api_key: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    timeout_s: float = 5.0,
) -> TargetInfo:
    """Probe /v1/models (required) plus optional /health and /slots endpoints."""
    raise NotImplementedError("V7A real_target probe_target not yet implemented")


async def run_real_benchmark(
    scenario: ScenarioConfig,
    target_url: str,
    *,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    cache_prompt: bool | None = None,
    ttft_mode: TtftMode = "first_non_empty",
    provenance: TraceProvenance | None = None,
    include_usage: bool | None = None,
) -> BenchmarkTrace:
    """Run a streaming benchmark against a real OpenAI-compatible server and capture trace."""
    raise NotImplementedError("V7A real_target run_real_benchmark not yet implemented")


def write_trace(
    trace: BenchmarkTrace,
    out_path: str | Path,
    *,
    api_key: str | None = None,
) -> Path:
    """Serialize a BenchmarkTrace as UTF-8 JSON with secret redaction."""
    raise NotImplementedError("V7A real_target write_trace not yet implemented")


def load_trace(path: str | Path) -> BenchmarkTrace:
    """Load and validate a BenchmarkTrace JSON file from disk."""
    raise NotImplementedError("V7A real_target load_trace not yet implemented")
