"""One-command concurrency ladder trace collector and prefix cache A/B runner (V8A)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

from infer_bench._redaction import redact_text, redact_value
from infer_bench.metrics import compute_latency_stats
from infer_bench.real_target import (
    LlamaServerConfig,
    LlamaServerProcess,
    TtftMode,
    load_trace,
    probe_target,
    run_real_benchmark,
    write_trace,
)
from infer_bench.schemas import (
    BenchmarkTrace,
    DatasetSample,
    LadderManifest,
    LadderStepEntry,
    PrefixCacheComparison,
    ScenarioConfig,
    TraceProvenance,
)

LADDER_SCHEMA_VERSION = "1.0"

_TTFT_MODES = frozenset(("first_non_empty", "content_only"))


def parse_ladder_concurrencies(raw: str | Sequence[int]) -> list[int]:
    """Parse, validate, and ascending-sort a non-empty list of unique positive concurrencies."""
    values: list[int] = []
    if isinstance(raw, str):
        if not raw.strip():
            raise ValueError("concurrencies must not be empty")
        for part in raw.split(","):
            token = part.strip()
            if not token or not token.isascii() or not token.isdigit():
                raise ValueError(f"invalid concurrency value: {part!r}")
            value = int(token)
            if value <= 0:
                raise ValueError(f"concurrency must be a positive integer, got {value!r}")
            values.append(value)
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"concurrency must be an integer, got {item!r}")
            if item <= 0:
                raise ValueError(f"concurrency must be a positive integer, got {item!r}")
            values.append(item)
    else:
        raise ValueError(
            "concurrencies must be a comma-separated string or a sequence of positive integers"
        )
    if not values:
        raise ValueError("concurrencies must not be empty")
    if len(set(values)) != len(values):
        raise ValueError("concurrencies must not contain duplicates")
    return sorted(values)


def _redact(text: str, secrets: Sequence[str]) -> str:
    return redact_text(text, secrets)


def _redact_value(value: Any, secrets: Sequence[str]) -> Any:
    return redact_value(value, secrets)


def _collect_secrets(api_key: str | None, llama_config: LlamaServerConfig | None) -> list[str]:
    secrets: set[str] = set()
    if api_key:
        secrets.add(api_key)
    if llama_config is not None and llama_config.api_key:
        secrets.add(llama_config.api_key)
    return sorted(secrets, key=len, reverse=True)


def _redact_provenance(provenance: TraceProvenance, secrets: Sequence[str]) -> TraceProvenance:
    return TraceProvenance.from_dict(_redact_value(provenance.to_dict(), secrets))


def _write_report_json(payload: dict[str, Any], path: Path, secrets: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_redact_value(payload, secrets), ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _scrub_file(path: Path, secrets: Sequence[str]) -> None:
    if not secrets:
        return
    text = path.read_text(encoding="utf-8")
    scrubbed = _redact(text, secrets)
    if scrubbed != text:
        path.write_text(scrubbed, encoding="utf-8")


def write_ladder_manifest(
    manifest: LadderManifest,
    out_path: str | Path,
    *,
    api_key: str | None = None,
) -> Path:
    """Persist a LadderManifest JSON file with parent creation and optional api_key redaction."""
    if not isinstance(manifest, LadderManifest):
        raise ValueError("manifest must be a LadderManifest")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError(f"api_key must be a string or None, got {api_key!r}")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(manifest.to_dict(), api_key)
    text = redact_text(json.dumps(payload, ensure_ascii=False, indent=2), api_key)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_ladder_manifest(path: str | Path) -> LadderManifest:
    """Load and validate a LadderManifest JSON file from disk."""
    manifest_path = Path(path)
    raw_text = manifest_path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifest file {manifest_path} is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"manifest file {manifest_path} must contain a JSON object")
    if data.get("schema_version") != LADDER_SCHEMA_VERSION:
        raise ValueError(
            f"manifest file {manifest_path} has unsupported schema_version "
            f"{data.get('schema_version')!r}"
        )
    try:
        return LadderManifest.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"manifest file {manifest_path} has a missing or invalid field: {exc!r}"
        ) from exc


def load_ladder_traces(manifest_path: str | Path) -> dict[int, BenchmarkTrace]:
    """Load every step BenchmarkTrace referenced by a LadderManifest keyed by concurrency."""
    path = Path(manifest_path)
    manifest = load_ladder_manifest(path)
    if not manifest.steps:
        raise ValueError(f"manifest {path} contains no ladder steps")
    base_dir = path.parent
    traces: dict[int, BenchmarkTrace] = {}
    for step in manifest.steps:
        if step.concurrency in traces:
            raise ValueError(
                f"manifest {path} contains duplicate step concurrency {step.concurrency}"
            )
        raw_trace_path = Path(step.trace_path)
        resolved = (
            raw_trace_path if raw_trace_path.is_absolute() else base_dir / raw_trace_path
        )
        traces[step.concurrency] = load_trace(resolved)
    if sorted(traces.keys()) != sorted(manifest.concurrencies):
        raise ValueError(
            f"manifest {path} step concurrencies {sorted(traces.keys())} "
            f"do not match declared concurrencies {sorted(manifest.concurrencies)}"
        )
    return dict(sorted(traces.items()))


def _validate_target_args(
    target_url: str | None,
    llama_config: LlamaServerConfig | None,
) -> None:
    if (target_url is None) == (llama_config is None):
        raise ValueError("exactly one of target_url or llama_config must be provided")
    if target_url is not None and not isinstance(target_url, str):
        raise ValueError(f"target_url must be a string or None, got {target_url!r}")
    if llama_config is not None and not isinstance(llama_config, LlamaServerConfig):
        raise ValueError("llama_config must be a LlamaServerConfig or None")


def _validate_common(
    scenario: ScenarioConfig,
    *,
    api_key: str | None,
    temperature: float | None,
    ttft_mode: str,
    dataset_path: str | None,
) -> None:
    if not isinstance(scenario, ScenarioConfig):
        raise ValueError("scenario must be a ScenarioConfig")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError(f"api_key must be a string or None, got {api_key!r}")
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, int | float)
            or not math.isfinite(float(temperature))
            or float(temperature) < 0.0
        ):
            raise ValueError(
                f"temperature must be a finite number >= 0 or None, got {temperature!r}"
            )
    if ttft_mode not in _TTFT_MODES:
        raise ValueError(f"ttft_mode must be one of {sorted(_TTFT_MODES)}, got {ttft_mode!r}")
    if dataset_path is not None and not isinstance(dataset_path, str):
        raise ValueError(f"dataset_path must be a string or None, got {dataset_path!r}")


def _prepare_transport_url(target_url: str) -> str:
    if (
        not target_url
        or target_url.strip() != target_url
        or any(char.isspace() for char in target_url)
    ):
        raise ValueError(f"target_url must be a non-empty http(s) URL, got {target_url!r}")
    parts = urlsplit(target_url)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError(f"target_url must be a non-empty http(s) URL, got {target_url!r}")
    if parts.query or parts.fragment:
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return target_url


def _effective_api_key(
    api_key: str | None,
    llama_config: LlamaServerConfig | None,
) -> str | None:
    if api_key:
        return api_key
    if llama_config is not None and llama_config.api_key:
        return llama_config.api_key
    return api_key


@dataclass(slots=True)
class _ResolvedTarget:
    transport_url: str
    display_url: str
    provenance: TraceProvenance
    notes: list[str]


@asynccontextmanager
async def _open_target(
    *,
    target_url: str | None,
    llama_config: LlamaServerConfig | None,
    api_key: str | None,
    scenario: ScenarioConfig,
    temperature: float | None,
    cache_prompt: bool | None,
    ttft_mode: str,
    dataset_path: str | None,
):
    if llama_config is not None:
        async with LlamaServerProcess(llama_config) as process:
            base_provenance = process.provenance
            if base_provenance is None:
                raise RuntimeError("managed llama-server did not expose provenance")
            provenance = TraceProvenance.from_dict(base_provenance.to_dict())
            if temperature is not None:
                provenance.temperature = temperature
            if cache_prompt is not None:
                provenance.cache_prompt = cache_prompt
            provenance.ttft_mode = ttft_mode
            if dataset_path is not None:
                provenance.dataset_path = dataset_path
            if not provenance.model:
                provenance.model = scenario.model
            yield _ResolvedTarget(
                transport_url=process.base_url,
                display_url=process.base_url,
                provenance=provenance,
                notes=[
                    f"managed llama-server runtime={provenance.runtime} "
                    f"model={provenance.model}"
                ],
            )
        return

    assert target_url is not None
    transport_url = _prepare_transport_url(target_url)
    info = await probe_target(
        transport_url,
        api_key=api_key,
        extra_headers=scenario.extra_headers or None,
        timeout_s=scenario.timeout_s,
    )
    provenance = TraceProvenance(
        source="measured",
        runtime=info.runtime,
        model=scenario.model,
        dataset_path=dataset_path,
        temperature=temperature,
        cache_prompt=cache_prompt,
        ttft_mode=ttft_mode,
    )
    notes = [
        f"probed target runtime={info.runtime} healthy={str(info.healthy).lower()}",
    ]
    if info.slots_total is not None:
        notes.append(f"target slots idle={info.slots_idle}/{info.slots_total}")
    yield _ResolvedTarget(
        transport_url=transport_url,
        display_url=target_url,
        provenance=provenance,
        notes=notes,
    )


def _build_step_entry(
    concurrency: int,
    trace_path: str,
    report_path: str,
    trace: BenchmarkTrace,
) -> LadderStepEntry:
    report = trace.report
    tpot_values = [
        float(record.tpot_ms)
        for record in trace.requests
        if record.ok is True and record.tpot_ms is not None
    ]
    tpot_stats = compute_latency_stats(tpot_values)
    return LadderStepEntry(
        concurrency=concurrency,
        trace_path=trace_path,
        report_path=report_path,
        completed_requests=report.completed_requests,
        failed_requests=report.failed_requests,
        error_rate=report.error_rate,
        output_tokens_per_sec=report.output_tokens_per_sec,
        ttft_p95_ms=report.ttft_ms.p95 if report.ttft_ms is not None else None,
        tpot_p50_ms=tpot_stats.p50 if tpot_stats is not None else None,
        e2e_p95_ms=report.e2e_ms.p95 if report.e2e_ms is not None else None,
    )


async def run_concurrency_ladder(
    scenario: ScenarioConfig,
    concurrencies: str | Sequence[int],
    out_dir: str | Path,
    *,
    target_url: str | None = None,
    llama_config: LlamaServerConfig | None = None,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    cache_prompt: bool | None = None,
    ttft_mode: str = "first_non_empty",
    dataset_path: str | None = None,
) -> LadderManifest:
    """Collect real BenchmarkTrace and BenchmarkReport artifacts across ascending concurrencies."""
    _validate_common(
        scenario,
        api_key=api_key,
        temperature=temperature,
        ttft_mode=ttft_mode,
        dataset_path=dataset_path,
    )
    if cache_prompt is not None and not isinstance(cache_prompt, bool):
        raise ValueError(f"cache_prompt must be a boolean or None, got {cache_prompt!r}")
    _validate_target_args(target_url, llama_config)
    ladder = parse_ladder_concurrencies(concurrencies)
    effective_key = _effective_api_key(api_key, llama_config)
    secrets = _collect_secrets(api_key, llama_config)
    extra_secrets = [secret for secret in secrets if secret != effective_key]

    out_path = Path(out_dir)
    steps_dir = out_path / "steps"
    async with _open_target(
        target_url=target_url,
        llama_config=llama_config,
        api_key=effective_key,
        scenario=scenario,
        temperature=temperature,
        cache_prompt=cache_prompt,
        ttft_mode=ttft_mode,
        dataset_path=dataset_path,
    ) as resolved:
        entries: list[LadderStepEntry] = []
        for concurrency in ladder:
            step_scenario = replace(scenario, max_concurrency=concurrency)
            trace = await run_real_benchmark(
                step_scenario,
                resolved.transport_url,
                api_key=effective_key,
                samples=samples,
                temperature=temperature,
                cache_prompt=cache_prompt,
                ttft_mode=cast(TtftMode, ttft_mode),
                provenance=resolved.provenance,
            )
            trace_rel = f"steps/c{concurrency}_trace.json"
            report_rel = f"steps/c{concurrency}_report.json"
            trace_path = steps_dir / f"c{concurrency}_trace.json"
            report_path = steps_dir / f"c{concurrency}_report.json"
            write_trace(trace, trace_path, api_key=effective_key)
            _scrub_file(trace_path, extra_secrets)
            _write_report_json(trace.report.to_dict(), report_path, secrets)
            entries.append(_build_step_entry(concurrency, trace_rel, report_rel, trace))

        manifest = LadderManifest(
            schema_version=LADDER_SCHEMA_VERSION,
            scenario=_redact(scenario.name, secrets),
            target_url=_redact(resolved.display_url, secrets),
            concurrencies=ladder,
            provenance=_redact_provenance(resolved.provenance, secrets),
            steps=entries,
            notes=[_redact(note, secrets) for note in resolved.notes],
        )
        write_ladder_manifest(
            manifest,
            out_path / "manifest.json",
            api_key=effective_key,
        )
        return manifest


async def run_prefix_cache_ab(
    scenario: ScenarioConfig,
    out_dir: str | Path,
    *,
    target_url: str | None = None,
    llama_config: LlamaServerConfig | None = None,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    ttft_mode: str = "first_non_empty",
    dataset_path: str | None = None,
) -> PrefixCacheComparison:
    """Run paired cache_prompt=False vs cache_prompt=True benchmarks and quantify TTFT speedup."""
    _validate_common(
        scenario,
        api_key=api_key,
        temperature=temperature,
        ttft_mode=ttft_mode,
        dataset_path=dataset_path,
    )
    _validate_target_args(target_url, llama_config)
    effective_key = _effective_api_key(api_key, llama_config)
    secrets = _collect_secrets(api_key, llama_config)
    extra_secrets = [secret for secret in secrets if secret != effective_key]

    out_path = Path(out_dir)
    cold_path = out_path / "cold_trace.json"
    warm_path = out_path / "warm_trace.json"
    async with _open_target(
        target_url=target_url,
        llama_config=llama_config,
        api_key=effective_key,
        scenario=scenario,
        temperature=temperature,
        cache_prompt=None,
        ttft_mode=ttft_mode,
        dataset_path=dataset_path,
    ) as resolved:
        cold_trace = await run_real_benchmark(
            replace(scenario),
            resolved.transport_url,
            api_key=effective_key,
            samples=samples,
            temperature=temperature,
            cache_prompt=False,
            ttft_mode=cast(TtftMode, ttft_mode),
            provenance=resolved.provenance,
        )
        warm_trace = await run_real_benchmark(
            replace(scenario),
            resolved.transport_url,
            api_key=effective_key,
            samples=samples,
            temperature=temperature,
            cache_prompt=True,
            ttft_mode=cast(TtftMode, ttft_mode),
            provenance=resolved.provenance,
        )
        write_trace(cold_trace, cold_path, api_key=effective_key)
        write_trace(warm_trace, warm_path, api_key=effective_key)
        _scrub_file(cold_path, extra_secrets)
        _scrub_file(warm_path, extra_secrets)

        cold_ttft = cold_trace.report.ttft_ms
        warm_ttft = warm_trace.report.ttft_ms
        cold_p50 = cold_ttft.p50 if cold_ttft is not None else None
        cold_p95 = cold_ttft.p95 if cold_ttft is not None else None
        warm_p50 = warm_ttft.p50 if warm_ttft is not None else None
        warm_p95 = warm_ttft.p95 if warm_ttft is not None else None
        speedup = (
            cold_p50 / warm_p50
            if cold_p50 is not None and warm_p50 is not None and warm_p50 > 0.0
            else None
        )
        reduction = (
            (cold_p50 - warm_p50) / cold_p50 * 100.0
            if cold_p50 is not None and warm_p50 is not None and cold_p50 > 0.0
            else None
        )

        warmed = [record for record in warm_trace.requests if record.ok is True]
        warm_cached_tokens_total = sum(
            int(record.cached_tokens) for record in warmed if record.cached_tokens is not None
        )
        warm_prompt_tokens_total = sum(
            int(record.prompt_tokens) for record in warmed if record.prompt_tokens is not None
        )
        hit_rate = (
            warm_cached_tokens_total / warm_prompt_tokens_total
            if warm_prompt_tokens_total > 0
            else 0.0
        )

        comparison_provenance = TraceProvenance.from_dict(resolved.provenance.to_dict())
        comparison_provenance.cache_prompt = None
        comparison = PrefixCacheComparison(
            schema_version=LADDER_SCHEMA_VERSION,
            scenario=_redact(scenario.name, secrets),
            target_url=_redact(resolved.display_url, secrets),
            provenance=_redact_provenance(comparison_provenance, secrets),
            cold_trace_path="cold_trace.json",
            warm_trace_path="warm_trace.json",
            cold_ttft_p50_ms=cold_p50,
            warm_ttft_p50_ms=warm_p50,
            cold_ttft_p95_ms=cold_p95,
            warm_ttft_p95_ms=warm_p95,
            ttft_p50_speedup=speedup,
            ttft_p50_reduction_pct=reduction,
            warm_cached_tokens_total=warm_cached_tokens_total,
            warm_prompt_tokens_total=warm_prompt_tokens_total,
            warm_cache_hit_rate=hit_rate,
        )
        _write_report_json(
            comparison.to_dict(),
            out_path / "prefix_cache_ab.json",
            secrets,
        )
        return comparison
