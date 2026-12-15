"""Locked shared data contracts for infer-bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class MockConfig:
    host: str = "127.0.0.1"
    port: int = 0
    ttft_ms: float = 80.0
    itl_ms: float = 20.0
    default_output_tokens: int = 8
    prefix_cache_ttft_factor: float = 0.25
    fail_rate: float = 0.0
    disconnect_after_tokens: int | None = None
    prefix_len: int = 64


@dataclass(slots=True)
class ScenarioConfig:
    name: str
    model: str = "mock-llm"
    num_requests: int = 10
    max_concurrency: int = 4
    arrival_rate_rps: float | None = None
    prompt_chars: int = 128
    shared_prefix_ratio: float = 0.0
    max_tokens: int = 8
    timeout_s: float = 10.0
    seed: int = 42
    warmup_requests: int = 0
    include_usage: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class RequestRecord:
    ok: bool
    ttft_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    e2e_ms: float | None = None
    output_tokens: int = 0
    error_type: str | None = None
    status_code: int | None = None


@dataclass(slots=True)
class LatencyStats:
    count: int
    mean: float
    p50: float
    p95: float
    p99: float
    min: float
    max: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatencyStats:
        return cls(
            count=int(data["count"]),
            mean=float(data["mean"]),
            p50=float(data["p50"]),
            p95=float(data["p95"]),
            p99=float(data["p99"]),
            min=float(data["min"]),
            max=float(data["max"]),
        )


@dataclass(slots=True)
class BenchmarkReport:
    scenario: str
    target_url: str
    total_requests: int
    completed_requests: int
    failed_requests: int
    error_rate: float
    duration_s: float
    rps: float
    output_tokens_per_sec: float
    ttft_ms: LatencyStats | None
    itl_ms: LatencyStats | None
    e2e_ms: LatencyStats | None
    errors: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "target_url": self.target_url,
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "failed_requests": self.failed_requests,
            "error_rate": self.error_rate,
            "duration_s": self.duration_s,
            "rps": self.rps,
            "output_tokens_per_sec": self.output_tokens_per_sec,
            "ttft_ms": self.ttft_ms.to_dict() if self.ttft_ms is not None else None,
            "itl_ms": self.itl_ms.to_dict() if self.itl_ms is not None else None,
            "e2e_ms": self.e2e_ms.to_dict() if self.e2e_ms is not None else None,
            "errors": dict(self.errors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkReport:
        ttft_raw = data.get("ttft_ms")
        itl_raw = data.get("itl_ms")
        e2e_raw = data.get("e2e_ms")
        return cls(
            scenario=str(data["scenario"]),
            target_url=str(data["target_url"]),
            total_requests=int(data["total_requests"]),
            completed_requests=int(data["completed_requests"]),
            failed_requests=int(data["failed_requests"]),
            error_rate=float(data["error_rate"]),
            duration_s=float(data["duration_s"]),
            rps=float(data["rps"]),
            output_tokens_per_sec=float(data["output_tokens_per_sec"]),
            ttft_ms=LatencyStats.from_dict(ttft_raw) if ttft_raw is not None else None,
            itl_ms=LatencyStats.from_dict(itl_raw) if itl_raw is not None else None,
            e2e_ms=LatencyStats.from_dict(e2e_raw) if e2e_raw is not None else None,
            errors={str(k): int(v) for k, v in dict(data.get("errors", {})).items()},
        )


@dataclass(slots=True)
class CompareRules:
    max_ttft_p95_pct: float = 15.0
    max_itl_p95_pct: float = 15.0
    max_throughput_drop_pct: float = 10.0
    max_error_rate: float = 0.01


@dataclass(slots=True)
class CompareResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    deltas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EngineInfo:
    name: str
    available: bool
    executable: str | None = None
    modes: tuple[str, ...] = ("run",)
    source: str | None = None
    build_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "executable": self.executable,
            "modes": list(self.modes),
            "source": self.source,
            "build_hint": self.build_hint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EngineInfo:
        available = data["available"]
        if not isinstance(available, bool):
            raise ValueError(f"EngineInfo.available must be a bool, got {available!r}")
        modes_raw = data.get("modes", ("run",))
        if not isinstance(modes_raw, list | tuple):
            raise ValueError(f"EngineInfo.modes must be a list or tuple, got {modes_raw!r}")
        executable_raw = data.get("executable")
        source_raw = data.get("source")
        build_hint_raw = data.get("build_hint")
        return cls(
            name=str(data["name"]),
            available=available,
            executable=str(executable_raw) if executable_raw is not None else None,
            modes=tuple(str(item) for item in modes_raw),
            source=str(source_raw) if source_raw is not None else None,
            build_hint=str(build_hint_raw) if build_hint_raw is not None else None,
        )
