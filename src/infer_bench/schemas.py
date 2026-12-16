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
