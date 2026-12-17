"""Locked shared data contracts for infer-bench."""

from __future__ import annotations

import math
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


@dataclass(slots=True)
class SuiteCaseConfig:
    name: str
    scenario: str
    baseline: str | None = None


@dataclass(slots=True)
class SuiteConfig:
    name: str
    engines: tuple[str, ...] = ("python",)
    cases: tuple[SuiteCaseConfig, ...] = ()
    target: str | None = None
    rounds: int = 1
    warmup_rounds: int = 0
    rules: CompareRules = field(default_factory=CompareRules)


@dataclass(slots=True)
class SuiteCaseResult:
    case: str
    engine: str
    passed: bool
    rounds_total: int
    rounds_measured: int
    median_report: BenchmarkReport | None = None
    compare: CompareResult | None = None
    failures: list[str] = field(default_factory=list)
    report_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "engine": self.engine,
            "passed": self.passed,
            "rounds_total": self.rounds_total,
            "rounds_measured": self.rounds_measured,
            "median_report": (
                self.median_report.to_dict() if self.median_report is not None else None
            ),
            "compare": self.compare.to_dict() if self.compare is not None else None,
            "failures": list(self.failures),
            "report_paths": list(self.report_paths),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteCaseResult:
        passed = data["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"SuiteCaseResult.passed must be a bool, got {passed!r}")
        median_raw = data.get("median_report")
        compare_raw = data.get("compare")
        compare_obj: CompareResult | None = None
        if compare_raw is not None:
            if not isinstance(compare_raw, dict):
                raise ValueError("SuiteCaseResult.compare must be a dict or None")
            cmp_passed = compare_raw["passed"]
            if not isinstance(cmp_passed, bool):
                raise ValueError("CompareResult.passed must be a bool")
            compare_obj = CompareResult(
                passed=cmp_passed,
                failures=[str(item) for item in list(compare_raw.get("failures", []))],
                deltas={str(k): float(v) for k, v in dict(compare_raw.get("deltas", {})).items()},
            )
        return cls(
            case=str(data["case"]),
            engine=str(data["engine"]),
            passed=passed,
            rounds_total=int(data["rounds_total"]),
            rounds_measured=int(data["rounds_measured"]),
            median_report=(
                BenchmarkReport.from_dict(median_raw) if median_raw is not None else None
            ),
            compare=compare_obj,
            failures=[str(item) for item in list(data.get("failures", []))],
            report_paths=[str(item) for item in list(data.get("report_paths", []))],
        )


@dataclass(slots=True)
class SuiteReport:
    name: str
    target_url: str
    engines: list[str]
    rounds: int
    warmup_rounds: int
    passed: bool
    results: list[SuiteCaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target_url": self.target_url,
            "engines": list(self.engines),
            "rounds": self.rounds,
            "warmup_rounds": self.warmup_rounds,
            "passed": self.passed,
            "results": [item.to_dict() for item in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteReport:
        passed = data["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"SuiteReport.passed must be a bool, got {passed!r}")
        engines_raw = data["engines"]
        if not isinstance(engines_raw, list):
            raise ValueError("SuiteReport.engines must be a list")
        results_raw = data.get("results", [])
        if not isinstance(results_raw, list):
            raise ValueError("SuiteReport.results must be a list")
        return cls(
            name=str(data["name"]),
            target_url=str(data["target_url"]),
            engines=[str(item) for item in engines_raw],
            rounds=int(data["rounds"]),
            warmup_rounds=int(data["warmup_rounds"]),
            passed=passed,
            results=[SuiteCaseResult.from_dict(item) for item in results_raw],
        )


@dataclass(slots=True)
class SweepSloRules:
    max_ttft_p95_ms: float | None = None
    max_itl_p95_ms: float | None = None
    max_e2e_p95_ms: float | None = None
    max_error_rate: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SweepSloRules:
        def _opt_float(key: str) -> float | None:
            raw = data.get(key)
            return None if raw is None else float(raw)

        return cls(
            max_ttft_p95_ms=_opt_float("max_ttft_p95_ms"),
            max_itl_p95_ms=_opt_float("max_itl_p95_ms"),
            max_e2e_p95_ms=_opt_float("max_e2e_p95_ms"),
            max_error_rate=float(data.get("max_error_rate", 0.01)),
        )


@dataclass(slots=True)
class SweepStepResult:
    concurrency: int
    passed: bool
    report: BenchmarkReport | None = None
    failures: list[str] = field(default_factory=list)
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "passed": self.passed,
            "report": self.report.to_dict() if self.report is not None else None,
            "failures": list(self.failures),
            "report_path": self.report_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SweepStepResult:
        passed = data["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"SweepStepResult.passed must be a bool, got {passed!r}")
        report_raw = data.get("report")
        report_path_raw = data.get("report_path")
        return cls(
            concurrency=int(data["concurrency"]),
            passed=passed,
            report=BenchmarkReport.from_dict(report_raw) if report_raw is not None else None,
            failures=[str(item) for item in list(data.get("failures", []))],
            report_path=str(report_path_raw) if report_path_raw is not None else None,
        )


@dataclass(slots=True)
class SweepReport:
    scenario: str
    engine: str
    target_url: str
    concurrencies: list[int]
    rules: SweepSloRules
    stopped_early: bool
    max_safe_concurrency: int | None
    peak_safe_tok_s: float
    steps: list[SweepStepResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "engine": self.engine,
            "target_url": self.target_url,
            "concurrencies": list(self.concurrencies),
            "rules": self.rules.to_dict(),
            "stopped_early": self.stopped_early,
            "max_safe_concurrency": self.max_safe_concurrency,
            "peak_safe_tok_s": self.peak_safe_tok_s,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SweepReport:
        stopped_early = data["stopped_early"]
        if not isinstance(stopped_early, bool):
            raise ValueError(f"SweepReport.stopped_early must be a bool, got {stopped_early!r}")
        concurrencies_raw = data["concurrencies"]
        if not isinstance(concurrencies_raw, list):
            raise ValueError("SweepReport.concurrencies must be a list")
        steps_raw = data.get("steps", [])
        if not isinstance(steps_raw, list):
            raise ValueError("SweepReport.steps must be a list")
        max_safe_raw = data.get("max_safe_concurrency")
        return cls(
            scenario=str(data["scenario"]),
            engine=str(data["engine"]),
            target_url=str(data["target_url"]),
            concurrencies=[int(item) for item in concurrencies_raw],
            rules=SweepSloRules.from_dict(dict(data["rules"])),
            stopped_early=stopped_early,
            max_safe_concurrency=None if max_safe_raw is None else int(max_safe_raw),
            peak_safe_tok_s=float(data["peak_safe_tok_s"]),
            steps=[SweepStepResult.from_dict(item) for item in steps_raw],
        )


@dataclass(slots=True)
class DatasetSample:
    sample_id: str
    prompt: str
    system_prompt: str | None = None
    source_format: str = "openai"
    char_len: int = 0
    bucket: str = "short"
    prefix_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSample:
        sys_raw = data.get("system_prompt")
        prefix_raw = data.get("prefix_group")
        prompt = str(data["prompt"])
        return cls(
            sample_id=str(data["sample_id"]),
            prompt=prompt,
            system_prompt=None if sys_raw is None else str(sys_raw),
            source_format=str(data.get("source_format", "openai")),
            char_len=int(data.get("char_len", len(prompt))),
            bucket=str(data.get("bucket", "short")),
            prefix_group=None if prefix_raw is None else str(prefix_raw),
        )


@dataclass(slots=True)
class DatasetSummary:
    total_lines: int
    valid_samples: int
    skipped_lines: int
    bucket_counts: dict[str, int]
    mean_prompt_chars: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_lines": self.total_lines,
            "valid_samples": self.valid_samples,
            "skipped_lines": self.skipped_lines,
            "bucket_counts": dict(self.bucket_counts),
            "mean_prompt_chars": self.mean_prompt_chars,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSummary:
        counts_raw = data.get("bucket_counts", {})
        if not isinstance(counts_raw, dict):
            raise ValueError("DatasetSummary.bucket_counts must be a mapping")
        return cls(
            total_lines=int(data["total_lines"]),
            valid_samples=int(data["valid_samples"]),
            skipped_lines=int(data["skipped_lines"]),
            bucket_counts={str(k): int(v) for k, v in counts_raw.items()},
            mean_prompt_chars=float(data["mean_prompt_chars"]),
        )


@dataclass(slots=True)
class ReasoningSplit:
    reasoning_text: str
    content_text: str
    reasoning_chunks: int
    content_chunks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReasoningSplit:
        return cls(
            reasoning_text=str(data.get("reasoning_text", "")),
            content_text=str(data.get("content_text", "")),
            reasoning_chunks=int(data.get("reasoning_chunks", 0)),
            content_chunks=int(data.get("content_chunks", 0)),
        )


@dataclass(slots=True)
class CiGateSummary:
    kind: str
    title: str
    passed: bool
    total_checks: int
    failed_checks: int
    failures: list[str] = field(default_factory=list)
    junit_xml_path: str | None = None
    markdown_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "passed": self.passed,
            "total_checks": self.total_checks,
            "failed_checks": self.failed_checks,
            "failures": list(self.failures),
            "junit_xml_path": self.junit_xml_path,
            "markdown_path": self.markdown_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CiGateSummary:
        passed = data["passed"]
        if not isinstance(passed, bool):
            raise ValueError(f"CiGateSummary.passed must be a bool, got {passed!r}")
        junit_raw = data.get("junit_xml_path")
        md_raw = data.get("markdown_path")
        return cls(
            kind=str(data["kind"]),
            title=str(data["title"]),
            passed=passed,
            total_checks=int(data["total_checks"]),
            failed_checks=int(data["failed_checks"]),
            failures=[str(item) for item in list(data.get("failures", []))],
            junit_xml_path=None if junit_raw is None else str(junit_raw),
            markdown_path=None if md_raw is None else str(md_raw),
        )


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {value!r}")
    return value


def _opt_int(data: dict[str, Any], key: str) -> int | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{key} must be an int or None, got {raw!r}")
    return raw


def _opt_float(data: dict[str, Any], key: str) -> float | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{key} must be a float or None, got {raw!r}")
    return float(raw)


def _opt_str(data: dict[str, Any], key: str) -> str | None:
    raw = data.get(key)
    return None if raw is None else str(raw)


def _opt_bool(data: dict[str, Any], key: str) -> bool | None:
    raw = data.get(key)
    if raw is None:
        return None
    return _require_bool(raw, key)


@dataclass(slots=True)
class TargetInfo:
    target_url: str
    models: list[str] = field(default_factory=list)
    healthy: bool = True
    runtime: str = "openai-compatible"
    slots_total: int | None = None
    slots_idle: int | None = None
    raw_health: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_url": self.target_url,
            "models": list(self.models),
            "healthy": self.healthy,
            "runtime": self.runtime,
            "slots_total": self.slots_total,
            "slots_idle": self.slots_idle,
            "raw_health": dict(self.raw_health) if self.raw_health is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetInfo:
        healthy = _require_bool(data.get("healthy", True), "TargetInfo.healthy")
        models_raw = data.get("models", [])
        if not isinstance(models_raw, list):
            raise ValueError("TargetInfo.models must be a list")
        raw_health = data.get("raw_health")
        if raw_health is not None and not isinstance(raw_health, dict):
            raise ValueError("TargetInfo.raw_health must be a dict or None")
        return cls(
            target_url=str(data["target_url"]),
            models=[str(item) for item in models_raw],
            healthy=healthy,
            runtime=str(data.get("runtime", "openai-compatible")),
            slots_total=_opt_int(data, "slots_total"),
            slots_idle=_opt_int(data, "slots_idle"),
            raw_health=dict(raw_health) if raw_health is not None else None,
        )


@dataclass(slots=True)
class TraceProvenance:
    source: str = "measured"
    runtime: str = "openai-compatible"
    runtime_version: str | None = None
    model: str = ""
    model_path: str | None = None
    model_sha256: str | None = None
    server_args: dict[str, Any] = field(default_factory=dict)
    dataset_path: str | None = None
    temperature: float | None = None
    cache_prompt: bool | None = None
    ttft_mode: str = "first_non_empty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "runtime": self.runtime,
            "runtime_version": self.runtime_version,
            "model": self.model,
            "model_path": self.model_path,
            "model_sha256": self.model_sha256,
            "server_args": dict(self.server_args),
            "dataset_path": self.dataset_path,
            "temperature": self.temperature,
            "cache_prompt": self.cache_prompt,
            "ttft_mode": self.ttft_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceProvenance:
        server_args_raw = data.get("server_args", {})
        if not isinstance(server_args_raw, dict):
            raise ValueError("TraceProvenance.server_args must be a mapping")
        return cls(
            source=str(data.get("source", "measured")),
            runtime=str(data.get("runtime", "openai-compatible")),
            runtime_version=_opt_str(data, "runtime_version"),
            model=str(data.get("model", "")),
            model_path=_opt_str(data, "model_path"),
            model_sha256=_opt_str(data, "model_sha256"),
            server_args=dict(server_args_raw),
            dataset_path=_opt_str(data, "dataset_path"),
            temperature=_opt_float(data, "temperature"),
            cache_prompt=_opt_bool(data, "cache_prompt"),
            ttft_mode=str(data.get("ttft_mode", "first_non_empty")),
        )


@dataclass(slots=True)
class RequestTraceRecord:
    request_id: str
    arrival_offset_ms: float
    ok: bool
    prompt_tokens: int | None = None
    output_tokens: int = 0
    cached_tokens: int | None = None
    ttft_ms: float | None = None
    first_content_ms: float | None = None
    tpot_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    e2e_ms: float | None = None
    reasoning_chunks: int = 0
    content_chunks: int = 0
    prefix_group: str | None = None
    prefix_tokens: int | None = None
    error_type: str | None = None
    status_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "arrival_offset_ms": self.arrival_offset_ms,
            "ok": self.ok,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "ttft_ms": self.ttft_ms,
            "first_content_ms": self.first_content_ms,
            "tpot_ms": self.tpot_ms,
            "itl_ms": list(self.itl_ms),
            "e2e_ms": self.e2e_ms,
            "reasoning_chunks": self.reasoning_chunks,
            "content_chunks": self.content_chunks,
            "prefix_group": self.prefix_group,
            "prefix_tokens": self.prefix_tokens,
            "error_type": self.error_type,
            "status_code": self.status_code,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequestTraceRecord:
        ok = _require_bool(data["ok"], "RequestTraceRecord.ok")
        itl_raw = data.get("itl_ms", [])
        if not isinstance(itl_raw, list):
            raise ValueError("RequestTraceRecord.itl_ms must be a list")
        return cls(
            request_id=str(data["request_id"]),
            arrival_offset_ms=float(data["arrival_offset_ms"]),
            ok=ok,
            prompt_tokens=_opt_int(data, "prompt_tokens"),
            output_tokens=int(data.get("output_tokens", 0)),
            cached_tokens=_opt_int(data, "cached_tokens"),
            ttft_ms=_opt_float(data, "ttft_ms"),
            first_content_ms=_opt_float(data, "first_content_ms"),
            tpot_ms=_opt_float(data, "tpot_ms"),
            itl_ms=[float(item) for item in itl_raw],
            e2e_ms=_opt_float(data, "e2e_ms"),
            reasoning_chunks=int(data.get("reasoning_chunks", 0)),
            content_chunks=int(data.get("content_chunks", 0)),
            prefix_group=_opt_str(data, "prefix_group"),
            prefix_tokens=_opt_int(data, "prefix_tokens"),
            error_type=_opt_str(data, "error_type"),
            status_code=_opt_int(data, "status_code"),
        )


@dataclass(slots=True)
class BenchmarkTrace:
    schema_version: str
    scenario: str
    target_url: str
    provenance: TraceProvenance
    report: BenchmarkReport
    requests: list[RequestTraceRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "target_url": self.target_url,
            "provenance": self.provenance.to_dict(),
            "report": self.report.to_dict(),
            "requests": [item.to_dict() for item in self.requests],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkTrace:
        prov_raw = data["provenance"]
        if not isinstance(prov_raw, dict):
            raise ValueError("BenchmarkTrace.provenance must be a mapping")
        report_raw = data["report"]
        if not isinstance(report_raw, dict):
            raise ValueError("BenchmarkTrace.report must be a mapping")
        requests_raw = data.get("requests", [])
        if not isinstance(requests_raw, list):
            raise ValueError("BenchmarkTrace.requests must be a list")
        return cls(
            schema_version=str(data["schema_version"]),
            scenario=str(data["scenario"]),
            target_url=str(data["target_url"]),
            provenance=TraceProvenance.from_dict(prov_raw),
            report=BenchmarkReport.from_dict(report_raw),
            requests=[RequestTraceRecord.from_dict(item) for item in requests_raw],
        )


@dataclass(slots=True)
class ParityMetricDelta:
    metric: str
    measured: float | None
    simulated: float | None
    abs_diff: float | None
    rel_error_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParityMetricDelta:
        return cls(
            metric=str(data["metric"]),
            measured=_opt_float(data, "measured"),
            simulated=_opt_float(data, "simulated"),
            abs_diff=_opt_float(data, "abs_diff"),
            rel_error_pct=_opt_float(data, "rel_error_pct"),
        )


@dataclass(slots=True)
class SimSummarySnapshot:
    strategy: str
    simulated: bool
    cost_model_version: str
    total_requests: int
    completed_requests: int
    makespan_ms: float
    rps: float
    output_tokens_per_sec: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    e2e_p95_ms: float | None
    avg_decode_batch_size: float = 0.0
    prefix_token_hit_rate: float = 0.0
    kv_peak_physical_blocks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimSummarySnapshot:
        simulated = _require_bool(data["simulated"], "SimSummarySnapshot.simulated")
        if not simulated:
            raise ValueError("SimSummarySnapshot.simulated must be True")
        return cls(
            strategy=str(data["strategy"]),
            simulated=simulated,
            cost_model_version=str(data["cost_model_version"]),
            total_requests=int(data["total_requests"]),
            completed_requests=int(data["completed_requests"]),
            makespan_ms=float(data["makespan_ms"]),
            rps=float(data["rps"]),
            output_tokens_per_sec=float(data["output_tokens_per_sec"]),
            ttft_p50_ms=_opt_float(data, "ttft_p50_ms"),
            ttft_p95_ms=_opt_float(data, "ttft_p95_ms"),
            tpot_p50_ms=_opt_float(data, "tpot_p50_ms"),
            tpot_p95_ms=_opt_float(data, "tpot_p95_ms"),
            e2e_p95_ms=_opt_float(data, "e2e_p95_ms"),
            avg_decode_batch_size=float(data.get("avg_decode_batch_size", 0.0)),
            prefix_token_hit_rate=float(data.get("prefix_token_hit_rate", 0.0)),
            kv_peak_physical_blocks=int(data.get("kv_peak_physical_blocks", 0)),
        )


@dataclass(slots=True)
class ParityRules:
    max_makespan_err_pct: float | None = None
    max_ttft_p50_err_pct: float | None = None
    max_ttft_p95_err_pct: float | None = None
    max_tpot_p50_err_pct: float | None = None
    max_e2e_p95_err_pct: float | None = None
    max_throughput_err_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParityRules:
        return cls(
            max_makespan_err_pct=_opt_float(data, "max_makespan_err_pct"),
            max_ttft_p50_err_pct=_opt_float(data, "max_ttft_p50_err_pct"),
            max_ttft_p95_err_pct=_opt_float(data, "max_ttft_p95_err_pct"),
            max_tpot_p50_err_pct=_opt_float(data, "max_tpot_p50_err_pct"),
            max_e2e_p95_err_pct=_opt_float(data, "max_e2e_p95_err_pct"),
            max_throughput_err_pct=_opt_float(data, "max_throughput_err_pct"),
        )


@dataclass(slots=True)
class ParityStepComparison:
    concurrency: int
    measured_rps: float
    measured_tok_s: float
    measured_ttft_p50_ms: float | None
    measured_ttft_p95_ms: float | None
    measured_tpot_p50_ms: float | None
    measured_e2e_p95_ms: float | None
    simulated_cb: SimSummarySnapshot | None = None
    simulated_fcfs: SimSummarySnapshot | None = None
    deltas: list[ParityMetricDelta] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "measured_rps": self.measured_rps,
            "measured_tok_s": self.measured_tok_s,
            "measured_ttft_p50_ms": self.measured_ttft_p50_ms,
            "measured_ttft_p95_ms": self.measured_ttft_p95_ms,
            "measured_tpot_p50_ms": self.measured_tpot_p50_ms,
            "measured_e2e_p95_ms": self.measured_e2e_p95_ms,
            "simulated_cb": self.simulated_cb.to_dict() if self.simulated_cb is not None else None,
            "simulated_fcfs": (
                self.simulated_fcfs.to_dict() if self.simulated_fcfs is not None else None
            ),
            "deltas": [item.to_dict() for item in self.deltas],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParityStepComparison:
        cb_raw = data.get("simulated_cb")
        fcfs_raw = data.get("simulated_fcfs")
        deltas_raw = data.get("deltas", [])
        if not isinstance(deltas_raw, list):
            raise ValueError("ParityStepComparison.deltas must be a list")
        return cls(
            concurrency=int(data["concurrency"]),
            measured_rps=float(data["measured_rps"]),
            measured_tok_s=float(data["measured_tok_s"]),
            measured_ttft_p50_ms=_opt_float(data, "measured_ttft_p50_ms"),
            measured_ttft_p95_ms=_opt_float(data, "measured_ttft_p95_ms"),
            measured_tpot_p50_ms=_opt_float(data, "measured_tpot_p50_ms"),
            measured_e2e_p95_ms=_opt_float(data, "measured_e2e_p95_ms"),
            simulated_cb=SimSummarySnapshot.from_dict(cb_raw) if cb_raw is not None else None,
            simulated_fcfs=(
                SimSummarySnapshot.from_dict(fcfs_raw) if fcfs_raw is not None else None
            ),
            deltas=[ParityMetricDelta.from_dict(item) for item in deltas_raw],
        )


@dataclass(slots=True)
class ParityReport:
    schema_version: str
    kind: str
    title: str
    measured_source: str
    simulated_source: str
    cost_model_version: str
    provenance: TraceProvenance
    passed: bool
    rules: ParityRules = field(default_factory=ParityRules)
    measured_report: BenchmarkReport | None = None
    simulated_cb: SimSummarySnapshot | None = None
    simulated_fcfs: SimSummarySnapshot | None = None
    deltas: list[ParityMetricDelta] = field(default_factory=list)
    steps: list[ParityStepComparison] = field(default_factory=list)
    measured_peak_concurrency: int | None = None
    simulated_peak_concurrency: int | None = None
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "title": self.title,
            "measured_source": self.measured_source,
            "simulated_source": self.simulated_source,
            "cost_model_version": self.cost_model_version,
            "provenance": self.provenance.to_dict(),
            "passed": self.passed,
            "rules": self.rules.to_dict(),
            "measured_report": (
                self.measured_report.to_dict() if self.measured_report is not None else None
            ),
            "simulated_cb": self.simulated_cb.to_dict() if self.simulated_cb is not None else None,
            "simulated_fcfs": (
                self.simulated_fcfs.to_dict() if self.simulated_fcfs is not None else None
            ),
            "deltas": [item.to_dict() for item in self.deltas],
            "steps": [item.to_dict() for item in self.steps],
            "measured_peak_concurrency": self.measured_peak_concurrency,
            "simulated_peak_concurrency": self.simulated_peak_concurrency,
            "failures": list(self.failures),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParityReport:
        kind = str(data["kind"])
        if kind not in ("single", "ladder"):
            raise ValueError(f"ParityReport.kind must be 'single' or 'ladder', got {kind!r}")
        passed = _require_bool(data["passed"], "ParityReport.passed")
        prov_raw = data["provenance"]
        if not isinstance(prov_raw, dict):
            raise ValueError("ParityReport.provenance must be a mapping")
        rules_raw = data.get("rules", {})
        if not isinstance(rules_raw, dict):
            raise ValueError("ParityReport.rules must be a mapping")
        measured_raw = data.get("measured_report")
        cb_raw = data.get("simulated_cb")
        fcfs_raw = data.get("simulated_fcfs")
        deltas_raw = data.get("deltas", [])
        steps_raw = data.get("steps", [])
        if not isinstance(deltas_raw, list) or not isinstance(steps_raw, list):
            raise ValueError("ParityReport.deltas and steps must be lists")
        return cls(
            schema_version=str(data["schema_version"]),
            kind=kind,
            title=str(data["title"]),
            measured_source=str(data["measured_source"]),
            simulated_source=str(data["simulated_source"]),
            cost_model_version=str(data["cost_model_version"]),
            provenance=TraceProvenance.from_dict(prov_raw),
            passed=passed,
            rules=ParityRules.from_dict(rules_raw),
            measured_report=(
                BenchmarkReport.from_dict(measured_raw) if measured_raw is not None else None
            ),
            simulated_cb=SimSummarySnapshot.from_dict(cb_raw) if cb_raw is not None else None,
            simulated_fcfs=(
                SimSummarySnapshot.from_dict(fcfs_raw) if fcfs_raw is not None else None
            ),
            deltas=[ParityMetricDelta.from_dict(item) for item in deltas_raw],
            steps=[ParityStepComparison.from_dict(item) for item in steps_raw],
            measured_peak_concurrency=_opt_int(data, "measured_peak_concurrency"),
            simulated_peak_concurrency=_opt_int(data, "simulated_peak_concurrency"),
            failures=[str(item) for item in list(data.get("failures", []))],
            notes=[str(item) for item in list(data.get("notes", []))],
        )


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int, got {value!r}")
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a float, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


def _require_int_list(value: Any, field_name: str) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list")
    return [_require_int(item, f"{field_name}[]") for item in value]


def _require_float_dict(value: Any, field_name: str) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping")
    return {
        str(k): _require_finite_float(v, f"{field_name}.{k}")
        for k, v in value.items()
    }


@dataclass(slots=True)
class LadderStepEntry:
    concurrency: int
    trace_path: str
    report_path: str | None = None
    completed_requests: int = 0
    failed_requests: int = 0
    error_rate: float = 0.0
    output_tokens_per_sec: float = 0.0
    ttft_p95_ms: float | None = None
    tpot_p50_ms: float | None = None
    e2e_p95_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LadderStepEntry:
        return cls(
            concurrency=_require_int(data["concurrency"], "LadderStepEntry.concurrency"),
            trace_path=str(data["trace_path"]),
            report_path=_opt_str(data, "report_path"),
            completed_requests=_require_int(
                data.get("completed_requests", 0), "LadderStepEntry.completed_requests"
            ),
            failed_requests=_require_int(
                data.get("failed_requests", 0), "LadderStepEntry.failed_requests"
            ),
            error_rate=_require_finite_float(
                data.get("error_rate", 0.0), "LadderStepEntry.error_rate"
            ),
            output_tokens_per_sec=_require_finite_float(
                data.get("output_tokens_per_sec", 0.0),
                "LadderStepEntry.output_tokens_per_sec",
            ),
            ttft_p95_ms=_opt_float(data, "ttft_p95_ms"),
            tpot_p50_ms=_opt_float(data, "tpot_p50_ms"),
            e2e_p95_ms=_opt_float(data, "e2e_p95_ms"),
        )


@dataclass(slots=True)
class LadderManifest:
    schema_version: str
    scenario: str
    target_url: str
    concurrencies: list[int]
    provenance: TraceProvenance
    steps: list[LadderStepEntry] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "target_url": self.target_url,
            "concurrencies": list(self.concurrencies),
            "provenance": self.provenance.to_dict(),
            "steps": [item.to_dict() for item in self.steps],
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LadderManifest:
        prov_raw = data["provenance"]
        if not isinstance(prov_raw, dict):
            raise ValueError("LadderManifest.provenance must be a mapping")
        steps_raw = data.get("steps", [])
        if not isinstance(steps_raw, list):
            raise ValueError("LadderManifest.steps must be a list")
        notes_raw = data.get("notes", [])
        if not isinstance(notes_raw, list):
            raise ValueError("LadderManifest.notes must be a list")
        return cls(
            schema_version=str(data["schema_version"]),
            scenario=str(data["scenario"]),
            target_url=str(data["target_url"]),
            concurrencies=_require_int_list(data["concurrencies"], "LadderManifest.concurrencies"),
            provenance=TraceProvenance.from_dict(prov_raw),
            steps=[LadderStepEntry.from_dict(item) for item in steps_raw],
            notes=[str(item) for item in notes_raw],
        )


@dataclass(slots=True)
class PrefixCacheComparison:
    schema_version: str
    scenario: str
    target_url: str
    provenance: TraceProvenance
    cold_trace_path: str | None
    warm_trace_path: str | None
    cold_ttft_p50_ms: float | None
    warm_ttft_p50_ms: float | None
    cold_ttft_p95_ms: float | None
    warm_ttft_p95_ms: float | None
    ttft_p50_speedup: float | None
    ttft_p50_reduction_pct: float | None
    warm_cached_tokens_total: int = 0
    warm_prompt_tokens_total: int = 0
    warm_cache_hit_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "target_url": self.target_url,
            "provenance": self.provenance.to_dict(),
            "cold_trace_path": self.cold_trace_path,
            "warm_trace_path": self.warm_trace_path,
            "cold_ttft_p50_ms": self.cold_ttft_p50_ms,
            "warm_ttft_p50_ms": self.warm_ttft_p50_ms,
            "cold_ttft_p95_ms": self.cold_ttft_p95_ms,
            "warm_ttft_p95_ms": self.warm_ttft_p95_ms,
            "ttft_p50_speedup": self.ttft_p50_speedup,
            "ttft_p50_reduction_pct": self.ttft_p50_reduction_pct,
            "warm_cached_tokens_total": self.warm_cached_tokens_total,
            "warm_prompt_tokens_total": self.warm_prompt_tokens_total,
            "warm_cache_hit_rate": self.warm_cache_hit_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrefixCacheComparison:
        prov_raw = data["provenance"]
        if not isinstance(prov_raw, dict):
            raise ValueError("PrefixCacheComparison.provenance must be a mapping")
        return cls(
            schema_version=str(data["schema_version"]),
            scenario=str(data["scenario"]),
            target_url=str(data["target_url"]),
            provenance=TraceProvenance.from_dict(prov_raw),
            cold_trace_path=_opt_str(data, "cold_trace_path"),
            warm_trace_path=_opt_str(data, "warm_trace_path"),
            cold_ttft_p50_ms=_opt_float(data, "cold_ttft_p50_ms"),
            warm_ttft_p50_ms=_opt_float(data, "warm_ttft_p50_ms"),
            cold_ttft_p95_ms=_opt_float(data, "cold_ttft_p95_ms"),
            warm_ttft_p95_ms=_opt_float(data, "warm_ttft_p95_ms"),
            ttft_p50_speedup=_opt_float(data, "ttft_p50_speedup"),
            ttft_p50_reduction_pct=_opt_float(data, "ttft_p50_reduction_pct"),
            warm_cached_tokens_total=_require_int(
                data.get("warm_cached_tokens_total", 0),
                "PrefixCacheComparison.warm_cached_tokens_total",
            ),
            warm_prompt_tokens_total=_require_int(
                data.get("warm_prompt_tokens_total", 0),
                "PrefixCacheComparison.warm_prompt_tokens_total",
            ),
            warm_cache_hit_rate=_require_finite_float(
                data.get("warm_cache_hit_rate", 0.0),
                "PrefixCacheComparison.warm_cache_hit_rate",
            ),
        )


@dataclass(slots=True)
class CalibrationParamChange:
    name: str
    before: float
    after: float
    rel_change_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationParamChange:
        return cls(
            name=str(data["name"]),
            before=_require_finite_float(data["before"], "CalibrationParamChange.before"),
            after=_require_finite_float(data["after"], "CalibrationParamChange.after"),
            rel_change_pct=_opt_float(data, "rel_change_pct"),
        )


@dataclass(slots=True)
class CalibrationMetricScore:
    fit_mape_pct: float
    holdout_mape_pct: float | None
    max_abs_err_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationMetricScore:
        return cls(
            fit_mape_pct=_require_finite_float(
                data["fit_mape_pct"], "CalibrationMetricScore.fit_mape_pct"
            ),
            holdout_mape_pct=_opt_float(data, "holdout_mape_pct"),
            max_abs_err_pct=_require_finite_float(
                data["max_abs_err_pct"], "CalibrationMetricScore.max_abs_err_pct"
            ),
        )


@dataclass(slots=True)
class CalibrationReport:
    schema_version: str
    title: str
    base_profile: str
    calibrated_profile_id: str
    measured_source: str
    simulated_source: str
    provenance: TraceProvenance
    fit_concurrencies: list[int]
    holdout_concurrencies: list[int]
    objective_metrics: list[str]
    evaluations: int
    passed: bool
    rules: ParityRules
    before_score: CalibrationMetricScore
    after_score: CalibrationMetricScore
    base_cost: dict[str, float]
    calibrated_cost: dict[str, float]
    param_changes: list[CalibrationParamChange]
    before_parity: ParityReport
    after_parity: ParityReport
    ts_profile_snippet: str
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "title": self.title,
            "base_profile": self.base_profile,
            "calibrated_profile_id": self.calibrated_profile_id,
            "measured_source": self.measured_source,
            "simulated_source": self.simulated_source,
            "provenance": self.provenance.to_dict(),
            "fit_concurrencies": list(self.fit_concurrencies),
            "holdout_concurrencies": list(self.holdout_concurrencies),
            "objective_metrics": list(self.objective_metrics),
            "evaluations": self.evaluations,
            "passed": self.passed,
            "rules": self.rules.to_dict(),
            "before_score": self.before_score.to_dict(),
            "after_score": self.after_score.to_dict(),
            "base_cost": dict(self.base_cost),
            "calibrated_cost": dict(self.calibrated_cost),
            "param_changes": [item.to_dict() for item in self.param_changes],
            "before_parity": self.before_parity.to_dict(),
            "after_parity": self.after_parity.to_dict(),
            "ts_profile_snippet": self.ts_profile_snippet,
            "failures": list(self.failures),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationReport:
        prov_raw = data["provenance"]
        if not isinstance(prov_raw, dict):
            raise ValueError("CalibrationReport.provenance must be a mapping")
        rules_raw = data.get("rules", {})
        if not isinstance(rules_raw, dict):
            raise ValueError("CalibrationReport.rules must be a mapping")
        obj_raw = data.get("objective_metrics")
        if not isinstance(obj_raw, list):
            raise ValueError("CalibrationReport.objective_metrics must be a list")
        before_score_raw = data["before_score"]
        after_score_raw = data["after_score"]
        if not isinstance(before_score_raw, dict) or not isinstance(after_score_raw, dict):
            raise ValueError("CalibrationReport.before_score and after_score must be mappings")
        changes_raw = data.get("param_changes", [])
        if not isinstance(changes_raw, list):
            raise ValueError("CalibrationReport.param_changes must be a list")
        before_parity_raw = data["before_parity"]
        after_parity_raw = data["after_parity"]
        if not isinstance(before_parity_raw, dict) or not isinstance(after_parity_raw, dict):
            raise ValueError("CalibrationReport.before_parity and after_parity must be mappings")
        failures_raw = data.get("failures", [])
        notes_raw = data.get("notes", [])
        if not isinstance(failures_raw, list) or not isinstance(notes_raw, list):
            raise ValueError("CalibrationReport.failures and notes must be lists")

        return cls(
            schema_version=str(data["schema_version"]),
            title=str(data["title"]),
            base_profile=str(data["base_profile"]),
            calibrated_profile_id=str(data["calibrated_profile_id"]),
            measured_source=str(data["measured_source"]),
            simulated_source=str(data["simulated_source"]),
            provenance=TraceProvenance.from_dict(prov_raw),
            fit_concurrencies=_require_int_list(
                data["fit_concurrencies"], "CalibrationReport.fit_concurrencies"
            ),
            holdout_concurrencies=_require_int_list(
                data["holdout_concurrencies"], "CalibrationReport.holdout_concurrencies"
            ),
            objective_metrics=[str(item) for item in obj_raw],
            evaluations=_require_int(data["evaluations"], "CalibrationReport.evaluations"),
            passed=_require_bool(data["passed"], "CalibrationReport.passed"),
            rules=ParityRules.from_dict(rules_raw),
            before_score=CalibrationMetricScore.from_dict(before_score_raw),
            after_score=CalibrationMetricScore.from_dict(after_score_raw),
            base_cost=_require_float_dict(data["base_cost"], "CalibrationReport.base_cost"),
            calibrated_cost=_require_float_dict(
                data["calibrated_cost"], "CalibrationReport.calibrated_cost"
            ),
            param_changes=[CalibrationParamChange.from_dict(item) for item in changes_raw],
            before_parity=ParityReport.from_dict(before_parity_raw),
            after_parity=ParityReport.from_dict(after_parity_raw),
            ts_profile_snippet=str(data["ts_profile_snippet"]),
            failures=[str(item) for item in failures_raw],
            notes=[str(item) for item in notes_raw],
        )
