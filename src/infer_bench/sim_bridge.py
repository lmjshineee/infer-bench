"""Bridge between real infer-bench traces and llm_server headless simulation (V7B)."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from infer_bench.metrics import compute_latency_stats
from infer_bench.schemas import (
    BenchmarkTrace,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    SimSummarySnapshot,
)

PARITY_SCHEMA_VERSION = "1.0"
ALLOWED_SCHEDULERS = ("continuous-batching", "fcfs")
ALLOWED_COST_MODEL_KEYS = (
    "stepOverheadMs",
    "prefillBaseMs",
    "prefillMsPerToken",
    "prefillMsPerAttentionPair",
    "decodeBaseMs",
    "decodeMsPerRequest",
    "decodeMsPerContextToken",
    "decodeFlopsPerRequest",
    "decodeFlopsPerSecond",
)
_ALLOWED_COST_KEY_SET = frozenset(ALLOWED_COST_MODEL_KEYS)
_POSITIVE_COST_MODEL_KEYS = frozenset(
    {
        "prefillMsPerToken",
        "decodeMsPerRequest",
        "decodeFlopsPerRequest",
        "decodeFlopsPerSecond",
    }
)

_METRIC_ORDER = (
    "makespan_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "e2e_p95_ms",
    "output_tokens_per_sec",
)
_RULE_METRICS = (
    ("max_makespan_err_pct", "makespan_ms"),
    ("max_ttft_p50_err_pct", "ttft_p50_ms"),
    ("max_ttft_p95_err_pct", "ttft_p95_ms"),
    ("max_tpot_p50_err_pct", "tpot_p50_ms"),
    ("max_e2e_p95_err_pct", "e2e_p95_ms"),
    ("max_throughput_err_pct", "output_tokens_per_sec"),
)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return _is_number(value) and math.isfinite(float(value))


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_finite_number(value: object, name: str) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _require_positive_number(value: object, name: str) -> float:
    number = _require_finite_number(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def trace_to_sim_requests(
    trace: BenchmarkTrace,
    *,
    default_prefix_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Convert successful real-trace requests into llm_server RequestSpec dicts."""
    successful = [record for record in trace.requests if record.ok is True]
    if not successful:
        raise ValueError("trace contains no successful requests to replay")

    requests: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for record in successful:
        request_id = record.request_id
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("successful trace request_id must be a non-empty string")
        if request_id in seen_ids:
            raise ValueError(f"duplicate successful trace request_id: {request_id!r}")
        seen_ids.add(request_id)

        arrival_ms = _require_finite_number(
            record.arrival_offset_ms,
            f"request {request_id!r} arrival_offset_ms",
        )
        if arrival_ms < 0.0:
            raise ValueError(
                f"request {request_id!r} arrival_offset_ms must be >= 0, got {arrival_ms!r}"
            )

        prompt_tokens = record.prompt_tokens
        if (
            isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens <= 0
        ):
            raise ValueError(
                f"request {request_id!r} prompt_tokens must be a positive integer, "
                f"got {prompt_tokens!r}"
            )

        output_tokens = record.output_tokens
        if (
            isinstance(output_tokens, bool)
            or not isinstance(output_tokens, int)
            or output_tokens <= 0
        ):
            raise ValueError(
                f"request {request_id!r} output_tokens must be a positive integer, "
                f"got {output_tokens!r}"
            )

        spec: dict[str, Any] = {
            "id": request_id,
            "arrivalTime": arrival_ms,
            "promptTokens": prompt_tokens,
            "maxNewTokens": output_tokens,
        }

        prefix_group = record.prefix_group
        if prefix_group is not None and not isinstance(prefix_group, str):
            raise ValueError(
                f"request {request_id!r} prefix_group must be a string or None, "
                f"got {prefix_group!r}"
            )
        if isinstance(prefix_group, str) and prefix_group != "":
            if not prefix_group.strip():
                raise ValueError(f"request {request_id!r} prefix_group must not be blank")
            prefix_tokens: object = record.prefix_tokens
            if prefix_tokens is None and prefix_group == "shared":
                prefix_tokens = default_prefix_tokens
            if prefix_tokens is not None:
                if (
                    isinstance(prefix_tokens, bool)
                    or not isinstance(prefix_tokens, int)
                    or not 1 <= prefix_tokens <= prompt_tokens
                ):
                    raise ValueError(
                        f"request {request_id!r} prefix tokens must be an integer in "
                        f"[1, {prompt_tokens}], got {prefix_tokens!r}"
                    )
                spec["prefix"] = {"key": prefix_group, "tokens": prefix_tokens}

        requests.append(spec)

    return requests


def _json_int(value: object, label: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not float(value).is_integer()
    ):
        raise ValueError(f"{label} must be a finite integer, got {value!r}")
    return int(value)


def _json_number(value: object, label: str) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _distribution_quantile(
    summary: Mapping[str, Any],
    *,
    distribution_key: str,
    quantile_key: str,
    label: str,
) -> float | None:
    distribution = summary.get(distribution_key)
    if distribution is None:
        return None
    if not isinstance(distribution, Mapping):
        raise ValueError(f"{label}.{distribution_key} must be an object or null")
    value = distribution.get(quantile_key)
    if value is None:
        return None
    return _json_number(value, f"{label}.{distribution_key}.{quantile_key}")


def _snapshot_from_summary(
    strategy: str,
    summary: Mapping[str, Any],
    cost_model_version: str,
) -> SimSummarySnapshot:
    label = f"runs[{strategy}]"

    avg_decode_raw = summary.get("avgDecodeBatchSize")
    avg_decode_batch_size = (
        0.0
        if avg_decode_raw is None
        else _json_number(avg_decode_raw, f"{label}.avgDecodeBatchSize")
    )

    prefix_raw = summary.get("prefixCache")
    if prefix_raw is None:
        prefix_token_hit_rate = 0.0
    else:
        if not isinstance(prefix_raw, Mapping):
            raise ValueError(f"{label}.prefixCache must be an object or null")
        hit_rate_raw = prefix_raw.get("tokenHitRate")
        prefix_token_hit_rate = (
            0.0
            if hit_rate_raw is None
            else _json_number(hit_rate_raw, f"{label}.prefixCache.tokenHitRate")
        )

    kv_peak_raw = summary.get("kvPeakPhysicalBlocks")
    kv_peak_physical_blocks = (
        0 if kv_peak_raw is None else _json_int(kv_peak_raw, f"{label}.kvPeakPhysicalBlocks")
    )

    return SimSummarySnapshot(
        strategy=strategy,
        simulated=True,
        cost_model_version=cost_model_version,
        total_requests=_json_int(summary.get("totalRequests"), f"{label}.totalRequests"),
        completed_requests=_json_int(
            summary.get("completedRequests"), f"{label}.completedRequests"
        ),
        makespan_ms=_json_number(summary.get("makespanMs"), f"{label}.makespanMs"),
        rps=_json_number(
            summary.get("throughputRequestsPerSecond"),
            f"{label}.throughputRequestsPerSecond",
        ),
        output_tokens_per_sec=_json_number(
            summary.get("throughputOutputTokensPerSecond"),
            f"{label}.throughputOutputTokensPerSecond",
        ),
        ttft_p50_ms=_distribution_quantile(
            summary,
            distribution_key="ttftMs",
            quantile_key="p50",
            label=label,
        ),
        ttft_p95_ms=_distribution_quantile(
            summary,
            distribution_key="ttftMs",
            quantile_key="p95",
            label=label,
        ),
        tpot_p50_ms=_distribution_quantile(
            summary,
            distribution_key="tpotMs",
            quantile_key="p50",
            label=label,
        ),
        tpot_p95_ms=_distribution_quantile(
            summary,
            distribution_key="tpotMs",
            quantile_key="p95",
            label=label,
        ),
        e2e_p95_ms=_distribution_quantile(
            summary,
            distribution_key="e2eMs",
            quantile_key="p95",
            label=label,
        ),
        avg_decode_batch_size=avg_decode_batch_size,
        prefix_token_hit_rate=prefix_token_hit_rate,
        kv_peak_physical_blocks=kv_peak_physical_blocks,
    )


def run_llm_server_replay(
    requests: Sequence[Mapping[str, Any]],
    *,
    llm_server_dir: str | Path,
    profile: str = "measured-m5-q4-0.5b",
    max_batch_size: int = 8,
    prefill_chunk_size: int = 512,
    max_num_batched_tokens: int = 4096,
    kv_blocks: int = 2048,
    block_size: int = 16,
    schedulers: Sequence[str] = ("continuous-batching", "fcfs"),
    cost_overrides: Mapping[str, float] | None = None,
    replay_cmd: Sequence[str] | None = None,
    timeout_s: float = 60.0,
) -> dict[str, SimSummarySnapshot]:
    """Replay request specs through llm_server and return validated simulated summaries."""
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("profile must be a non-empty string")

    if isinstance(requests, (str, bytes)):
        raise ValueError("requests must be a non-empty sequence of request mappings")
    try:
        raw_requests = list(requests)
    except TypeError as exc:
        raise ValueError("requests must be a non-empty sequence of request mappings") from exc
    if not raw_requests:
        raise ValueError("requests must not be empty")

    request_payload: list[dict[str, Any]] = []
    for index, request in enumerate(raw_requests):
        if not isinstance(request, Mapping):
            raise ValueError(f"requests[{index}] must be a mapping")
        request_payload.append(dict(request))

    engine_payload: dict[str, Any] = {
        "maxBatchSize": _require_positive_int(max_batch_size, "max_batch_size"),
        "prefillChunkSize": _require_positive_int(prefill_chunk_size, "prefill_chunk_size"),
        "maxNumBatchedTokens": _require_positive_int(
            max_num_batched_tokens, "max_num_batched_tokens"
        ),
        "kv": {
            "blockSize": _require_positive_int(block_size, "block_size"),
            "totalBlocks": _require_positive_int(kv_blocks, "kv_blocks"),
        },
    }
    has_cost_overrides = False
    if cost_overrides is not None:
        if not isinstance(cost_overrides, Mapping):
            raise ValueError("cost_overrides must be a mapping of cost model keys to floats")
        normalized_cost: dict[str, float] = {}
        for key, value in cost_overrides.items():
            if not isinstance(key, str) or key not in _ALLOWED_COST_KEY_SET:
                raise ValueError(
                    f"unsupported cost override key {key!r}; allowed: {ALLOWED_COST_MODEL_KEYS}"
                )
            if not _is_finite_number(value):
                raise ValueError(f"cost_overrides[{key!r}] must be a finite number, got {value!r}")
            numeric_value = float(value)
            if key in _POSITIVE_COST_MODEL_KEYS:
                if numeric_value <= 0.0:
                    raise ValueError(
                        f"cost_overrides[{key!r}] must be > 0, got {value!r}"
                    )
            elif numeric_value < 0.0:
                raise ValueError(
                    f"cost_overrides[{key!r}] must be >= 0, got {value!r}"
                )
            normalized_cost[key] = numeric_value
        if normalized_cost:
            has_cost_overrides = True
            engine_payload["cost"] = normalized_cost
    timeout_seconds = _require_positive_number(timeout_s, "timeout_s")

    if isinstance(schedulers, (str, bytes)):
        raise ValueError("schedulers must be a sequence of scheduler names")
    try:
        scheduler_list = list(schedulers)
    except TypeError as exc:
        raise ValueError("schedulers must be a sequence of scheduler names") from exc
    if not scheduler_list:
        raise ValueError("schedulers must not be empty")
    for scheduler in scheduler_list:
        if not isinstance(scheduler, str) or scheduler not in ALLOWED_SCHEDULERS:
            raise ValueError(f"unsupported scheduler {scheduler!r}; allowed: {ALLOWED_SCHEDULERS}")

    if replay_cmd is None:
        server_dir = Path(llm_server_dir)
        replay_ts = server_dir / "src" / "cli" / "replay.ts"
        if not replay_ts.is_file():
            raise FileNotFoundError(f"llm_server replay CLI not found: {replay_ts}")
        command = ["node", "--import", "tsx", str(replay_ts), "--input", "-"]
        process_cwd: str | None = str(server_dir)
    else:
        if isinstance(replay_cmd, (str, bytes)):
            raise ValueError("replay_cmd must be a non-empty sequence of command arguments")
        try:
            raw_command = list(replay_cmd)
        except TypeError as exc:
            raise ValueError(
                "replay_cmd must be a non-empty sequence of command arguments"
            ) from exc
        if not raw_command or not all(
            isinstance(part, (str, Path)) and str(part) for part in raw_command
        ):
            raise ValueError("replay_cmd must be a non-empty sequence of command arguments")
        command = [str(part) for part in raw_command]
        process_cwd = None

    payload = {
        "profile": profile.strip(),
        "engine": engine_payload,
        "schedulers": scheduler_list,
        "requests": request_payload,
    }
    try:
        stdin_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"replay payload is not valid JSON: {exc}") from exc

    try:
        completed = subprocess.run(
            command,
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout_seconds,
            cwd=process_cwd,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"llm_server replay timed out after {timeout_seconds:g}s") from exc
    except OSError as exc:
        raise RuntimeError(f"failed to execute llm_server replay: {exc}") from exc

    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        detail = stderr.strip() or stdout.strip() or "no subprocess output"
        raise RuntimeError(f"llm_server replay exited with code {completed.returncode}: {detail}")

    try:
        raw_output = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"llm_server replay returned invalid JSON: {exc}") from exc
    if not isinstance(raw_output, dict):
        raise ValueError("llm_server replay output must be a JSON object")
    if raw_output.get("simulated") is not True:
        raise ValueError("llm_server replay output must declare simulated=true")

    cost_model_raw = raw_output.get("costModelVersion")
    if not isinstance(cost_model_raw, str) or not cost_model_raw.strip():
        raise ValueError("llm_server replay output must include a non-empty costModelVersion")
    cost_model_version = cost_model_raw.strip()
    if has_cost_overrides and "+override" not in cost_model_version:
        raise ValueError(
            f"llm_server replay did not confirm cost overrides in costModelVersion: "
            f"{cost_model_version!r}"
        )

    runs_raw = raw_output.get("runs")
    if not isinstance(runs_raw, list) or not runs_raw:
        raise ValueError("llm_server replay output must contain a non-empty 'runs' list")

    snapshots: dict[str, SimSummarySnapshot] = {}
    for index, run_raw in enumerate(runs_raw):
        if not isinstance(run_raw, dict):
            raise ValueError(f"runs[{index}] must be an object")
        strategy = run_raw.get("strategy")
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError(f"runs[{index}].strategy must be a non-empty string")
        summary_raw = run_raw.get("summary")
        if not isinstance(summary_raw, dict):
            raise ValueError(f"runs[{index}].summary must be an object")
        if summary_raw.get("simulated") is not True:
            raise ValueError(f"runs[{index}].summary.simulated must be true")
        summary_strategy = summary_raw.get("strategy")
        if summary_strategy is not None and summary_strategy != strategy:
            raise ValueError(f"runs[{index}].summary.strategy must match runs[{index}].strategy")
        if strategy in snapshots:
            raise ValueError(f"duplicate strategy in replay output: {strategy!r}")
        snapshots[strategy] = _snapshot_from_summary(strategy, summary_raw, cost_model_version)

    unexpected_schedulers = [s for s in snapshots if s not in scheduler_list]
    if unexpected_schedulers:
        raise ValueError(
            f"llm_server replay output returned unrequested scheduler(s): {unexpected_schedulers}"
        )

    return snapshots


def _require_sim_snapshot(snapshot: object, *, label: str) -> SimSummarySnapshot:
    if not isinstance(snapshot, SimSummarySnapshot):
        raise ValueError(f"{label} must be a SimSummarySnapshot")
    if snapshot.simulated is not True:
        raise ValueError(f"{label}.simulated must be True")
    if not isinstance(snapshot.cost_model_version, str) or not snapshot.cost_model_version.strip():
        raise ValueError(f"{label}.cost_model_version must be a non-empty string")
    return snapshot


def _normalize_rules(rules: ParityRules | None) -> ParityRules:
    if rules is None:
        return ParityRules()
    if not isinstance(rules, ParityRules):
        raise ValueError("rules must be a ParityRules instance or None")

    normalized: dict[str, float | None] = {}
    for attr_name, _metric in _RULE_METRICS:
        limit = getattr(rules, attr_name)
        if limit is None:
            normalized[attr_name] = None
            continue
        if not _is_finite_number(limit) or float(limit) < 0.0:
            raise ValueError(
                f"ParityRules.{attr_name} must be a non-negative finite number, got {limit!r}"
            )
        normalized[attr_name] = float(limit)
    return ParityRules(**normalized)


def _measured_tpot_p50(trace: BenchmarkTrace) -> float | None:
    tpot_values = [
        float(record.tpot_ms)
        for record in trace.requests
        if record.ok is True and record.tpot_ms is not None
    ]
    stats = compute_latency_stats(tpot_values)
    return None if stats is None else stats.p50


def _measured_metric_values(trace: BenchmarkTrace) -> dict[str, float | None]:
    report = trace.report
    return {
        "makespan_ms": float(report.duration_s) * 1000.0,
        "ttft_p50_ms": report.ttft_ms.p50 if report.ttft_ms is not None else None,
        "ttft_p95_ms": report.ttft_ms.p95 if report.ttft_ms is not None else None,
        "tpot_p50_ms": _measured_tpot_p50(trace),
        "e2e_p95_ms": report.e2e_ms.p95 if report.e2e_ms is not None else None,
        "output_tokens_per_sec": float(report.output_tokens_per_sec),
    }


def _simulated_metric_values(snapshot: SimSummarySnapshot) -> dict[str, float | None]:
    return {
        "makespan_ms": snapshot.makespan_ms,
        "ttft_p50_ms": snapshot.ttft_p50_ms,
        "ttft_p95_ms": snapshot.ttft_p95_ms,
        "tpot_p50_ms": snapshot.tpot_p50_ms,
        "e2e_p95_ms": snapshot.e2e_p95_ms,
        "output_tokens_per_sec": snapshot.output_tokens_per_sec,
    }


def _metric_delta(
    metric: str,
    measured: float | None,
    simulated: float | None,
) -> ParityMetricDelta:
    measured_value = None if measured is None else float(measured)
    simulated_value = None if simulated is None else float(simulated)
    abs_diff = None
    if measured_value is not None and simulated_value is not None:
        abs_diff = simulated_value - measured_value
    rel_error_pct = None
    if measured_value is not None and simulated_value is not None and measured_value > 0.0:
        rel_error_pct = (simulated_value - measured_value) / measured_value * 100.0
    return ParityMetricDelta(
        metric=metric,
        measured=measured_value,
        simulated=simulated_value,
        abs_diff=abs_diff,
        rel_error_pct=rel_error_pct,
    )


def _build_metric_deltas(
    measured: Mapping[str, float | None],
    simulated: SimSummarySnapshot,
) -> list[ParityMetricDelta]:
    simulated_values = _simulated_metric_values(simulated)
    return [
        _metric_delta(metric, measured[metric], simulated_values[metric])
        for metric in _METRIC_ORDER
    ]


def _evaluate_gate_failures(
    deltas: Sequence[ParityMetricDelta],
    rules: ParityRules,
    *,
    scope: str | None = None,
) -> list[str]:
    deltas_by_metric = {delta.metric: delta for delta in deltas}
    failures: list[str] = []
    for attr_name, metric in _RULE_METRICS:
        limit = getattr(rules, attr_name)
        if limit is None:
            continue
        label = metric if scope is None else f"{scope}: {metric}"
        delta = deltas_by_metric.get(metric)
        rel_error = None if delta is None else delta.rel_error_pct
        limit_value = float(limit)
        if rel_error is None or not math.isfinite(rel_error):
            failures.append(f"{label}: relative error unavailable; gate limit is ±{limit_value:g}%")
        elif abs(rel_error) > limit_value:
            failures.append(
                f"{label}: relative error {rel_error:.3f}% exceeds limit ±{limit_value:g}%"
            )
    return failures


def build_single_parity_report(
    trace: BenchmarkTrace,
    sim_runs: Mapping[str, SimSummarySnapshot],
    *,
    title: str | None = None,
    rules: ParityRules | None = None,
) -> ParityReport:
    """Build a single-run Real vs Sim parity report and evaluate optional parity gates."""
    if "continuous-batching" not in sim_runs:
        raise ValueError("sim_runs must contain a 'continuous-batching' snapshot")

    normalized_runs: dict[str, SimSummarySnapshot] = {}
    for strategy, snapshot in sim_runs.items():
        normalized_runs[strategy] = _require_sim_snapshot(snapshot, label=f"sim_runs[{strategy!r}]")

    normalized_rules = _normalize_rules(rules)
    cb_snapshot = normalized_runs["continuous-batching"]
    fcfs_snapshot = normalized_runs.get("fcfs")

    measured_values = _measured_metric_values(trace)
    deltas = _build_metric_deltas(measured_values, cb_snapshot)
    failures = _evaluate_gate_failures(deltas, normalized_rules)

    resolved_title = title if title is not None else f"Real vs Sim Parity · {trace.scenario}"
    return ParityReport(
        schema_version=PARITY_SCHEMA_VERSION,
        kind="single",
        title=resolved_title,
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version=cb_snapshot.cost_model_version,
        provenance=trace.provenance,
        passed=not failures,
        rules=normalized_rules,
        measured_report=trace.report,
        simulated_cb=cb_snapshot,
        simulated_fcfs=fcfs_snapshot,
        deltas=deltas,
        steps=[],
        measured_peak_concurrency=None,
        simulated_peak_concurrency=None,
        failures=failures,
        notes=[
            "Measured values come from real infer-bench traces (MEASURED).",
            "Simulated values come from llm_server's analytical cost model (SIMULATED).",
            "Single-request TPOT P50 is computed from successful per-request tpot_ms values.",
        ],
    )


def _peak_concurrency(
    steps: Sequence[ParityStepComparison],
    selector: Callable[[ParityStepComparison], float],
) -> int | None:
    best_concurrency: int | None = None
    best_value: float | None = None
    for step in steps:
        value = float(selector(step))
        if not math.isfinite(value) or value <= 0.0:
            continue
        if best_value is None or value > best_value:
            best_concurrency = step.concurrency
            best_value = value
    return best_concurrency


def build_ladder_parity_report(
    step_traces: Mapping[int, BenchmarkTrace],
    step_sim_runs: Mapping[int, Mapping[str, SimSummarySnapshot]],
    *,
    title: str | None = None,
    rules: ParityRules | None = None,
) -> ParityReport:
    """Build a concurrency-ladder Real vs Sim parity report with peak-knee comparison."""
    if not step_traces:
        raise ValueError("step_traces must not be empty")

    ordered_traces: list[tuple[int, BenchmarkTrace]] = []
    for concurrency, trace in step_traces.items():
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0:
            raise ValueError(
                f"step_traces concurrency must be a positive integer, got {concurrency!r}"
            )
        ordered_traces.append((concurrency, trace))
    ordered_traces.sort(key=lambda item: item[0])

    normalized_rules = _normalize_rules(rules)
    steps: list[ParityStepComparison] = []
    failures: list[str] = []
    cost_model_version: str | None = None

    for concurrency, trace in ordered_traces:
        if concurrency not in step_sim_runs:
            raise ValueError(f"step_sim_runs is missing concurrency {concurrency}")
        runs = step_sim_runs[concurrency]
        if not isinstance(runs, Mapping):
            raise ValueError(
                f"step_sim_runs[{concurrency}] must be a mapping of strategy snapshots"
            )
        if "continuous-batching" not in runs:
            raise ValueError(f"step_sim_runs[{concurrency}] must contain 'continuous-batching'")

        normalized_runs: dict[str, SimSummarySnapshot] = {}
        for strategy, snapshot in runs.items():
            normalized_runs[strategy] = _require_sim_snapshot(
                snapshot,
                label=f"step_sim_runs[{concurrency}][{strategy!r}]",
            )

        cb_snapshot = normalized_runs["continuous-batching"]
        fcfs_snapshot = normalized_runs.get("fcfs")
        if cost_model_version is None:
            cost_model_version = cb_snapshot.cost_model_version

        measured_values = _measured_metric_values(trace)
        deltas = _build_metric_deltas(measured_values, cb_snapshot)
        failures.extend(
            _evaluate_gate_failures(
                deltas,
                normalized_rules,
                scope=f"concurrency {concurrency}",
            )
        )

        steps.append(
            ParityStepComparison(
                concurrency=concurrency,
                measured_rps=float(trace.report.rps),
                measured_tok_s=float(trace.report.output_tokens_per_sec),
                measured_ttft_p50_ms=measured_values["ttft_p50_ms"],
                measured_ttft_p95_ms=measured_values["ttft_p95_ms"],
                measured_tpot_p50_ms=measured_values["tpot_p50_ms"],
                measured_e2e_p95_ms=measured_values["e2e_p95_ms"],
                simulated_cb=cb_snapshot,
                simulated_fcfs=fcfs_snapshot,
                deltas=deltas,
            )
        )

    measured_peak = _peak_concurrency(steps, lambda step: step.measured_tok_s)
    simulated_peak = _peak_concurrency(
        steps,
        lambda step: (
            step.simulated_cb.output_tokens_per_sec if step.simulated_cb is not None else 0.0
        ),
    )
    first_trace = ordered_traces[0][1]
    resolved_title = title if title is not None else "Real vs Sim Concurrency Ladder Parity"
    peak_note = (
        f"Measured throughput peaks at concurrency {measured_peak}; "
        f"simulated CB peaks at concurrency {simulated_peak}."
    )
    return ParityReport(
        schema_version=PARITY_SCHEMA_VERSION,
        kind="ladder",
        title=resolved_title,
        measured_source="measured",
        simulated_source="llm_server",
        cost_model_version=cost_model_version or "",
        provenance=first_trace.provenance,
        passed=not failures,
        rules=normalized_rules,
        measured_report=None,
        simulated_cb=None,
        simulated_fcfs=None,
        deltas=[],
        steps=steps,
        measured_peak_concurrency=measured_peak,
        simulated_peak_concurrency=simulated_peak,
        failures=failures,
        notes=[
            "Measured values come from real infer-bench traces (MEASURED).",
            "Simulated values come from llm_server's analytical cost model (SIMULATED).",
            "Per-step TPOT P50 is computed from successful per-request tpot_ms values.",
            peak_note,
        ],
    )


def _redact_text(text: str, api_key: str | None) -> str:
    if api_key:
        return text.replace(api_key, "***")
    return text


def _redact_json_value(value: Any, api_key: str | None) -> Any:
    if not api_key:
        return value
    if isinstance(value, str):
        return value.replace(api_key, "***")
    if isinstance(value, dict):
        return {
            _redact_text(str(key), api_key): _redact_json_value(item, api_key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_json_value(item, api_key) for item in value]
    return value


def _md_text(value: object, api_key: str | None) -> str:
    text = _redact_text(str(value), api_key)
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _fmt_number(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    number = float(value)
    if not math.isfinite(number):
        return str(number)
    if number == 0.0:
        return "0"
    return format(number, ".6g")


def _rule_limit(rules: ParityRules, metric: str) -> float | None:
    for attr_name, metric_name in _RULE_METRICS:
        if metric_name == metric:
            return getattr(rules, attr_name)
    return None


def _delta_gate(limit: float | None, rel_error_pct: float | None) -> str:
    if limit is None:
        return "-"
    if rel_error_pct is None or not math.isfinite(float(rel_error_pct)):
        return "FAIL"
    return "PASS" if abs(float(rel_error_pct)) <= float(limit) else "FAIL"


def _limit_text(limit: float | None) -> str:
    return "N/A" if limit is None else f"±{_fmt_number(limit)}"


def _render_single_markdown(
    report: ParityReport,
    api_key: str | None,
) -> list[str]:
    lines = [
        "## Single-Run Metric Comparison (MEASURED vs SIMULATED CB)",
        "",
        "| Metric | MEASURED | SIMULATED (CB) | Δ (Sim - Meas) "
        "| Rel Error % | Rule Limit % | Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for delta in report.deltas:
        limit = _rule_limit(report.rules, delta.metric)
        lines.append(
            f"| {_md_text(delta.metric, api_key)} "
            f"| {_fmt_number(delta.measured)} "
            f"| {_fmt_number(delta.simulated)} "
            f"| {_fmt_number(delta.abs_diff)} "
            f"| {_fmt_number(delta.rel_error_pct)} "
            f"| {_limit_text(limit)} "
            f"| {_delta_gate(limit, delta.rel_error_pct)} |"
        )

    fcfs = report.simulated_fcfs
    if fcfs is not None:
        lines.extend(
            [
                "",
                "## Simulated FCFS Reference",
                "",
                "The FCFS scheduler is an optional SIMULATED reference "
                "and is not the primary gate target.",
                "",
                "| Metric | SIMULATED (FCFS) |",
                "| --- | ---: |",
                f"| makespan_ms | {_fmt_number(fcfs.makespan_ms)} |",
                f"| output_tokens_per_sec | {_fmt_number(fcfs.output_tokens_per_sec)} |",
                f"| ttft_p50_ms | {_fmt_number(fcfs.ttft_p50_ms)} |",
                f"| ttft_p95_ms | {_fmt_number(fcfs.ttft_p95_ms)} |",
                f"| tpot_p50_ms | {_fmt_number(fcfs.tpot_p50_ms)} |",
                f"| e2e_p95_ms | {_fmt_number(fcfs.e2e_p95_ms)} |",
            ]
        )
    return lines


def _peak_shift_text(
    measured_peak: int | None,
    simulated_peak: int | None,
) -> str:
    if measured_peak is None or simulated_peak is None:
        return "N/A"
    return f"{simulated_peak - measured_peak:+d}"


def _render_ladder_markdown(
    report: ParityReport,
    api_key: str | None,
) -> list[str]:
    measured_peak_text = (
        "N/A" if report.measured_peak_concurrency is None else str(report.measured_peak_concurrency)
    )
    simulated_peak_text = (
        "N/A"
        if report.simulated_peak_concurrency is None
        else str(report.simulated_peak_concurrency)
    )
    peak_shift_text = _peak_shift_text(
        report.measured_peak_concurrency, report.simulated_peak_concurrency
    )
    lines = [
        "## Concurrency Ladder",
        "",
        f"- Measured throughput peak concurrency: **{measured_peak_text}**",
        f"- Simulated CB throughput peak concurrency: **{simulated_peak_text}**",
        f"- Peak shift (simulated - measured): **{peak_shift_text}**",
        "",
        "### Throughput by Concurrency (MEASURED vs SIMULATED)",
        "",
    ]
    has_fcfs = any(step.simulated_fcfs is not None for step in report.steps)
    if has_fcfs:
        lines.extend(
            [
                "| Concurrency | MEASURED RPS | SIMULATED CB RPS | "
                "MEASURED tok/s | SIMULATED CB tok/s | SIMULATED FCFS tok/s |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
    else:
        lines.extend(
            [
                "| Concurrency | MEASURED RPS | SIMULATED CB RPS | "
                "MEASURED tok/s | SIMULATED CB tok/s |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
    for step in report.steps:
        cb = step.simulated_cb
        row = (
            f"| {step.concurrency} "
            f"| {_fmt_number(step.measured_rps)} "
            f"| {_fmt_number(cb.rps if cb is not None else None)} "
            f"| {_fmt_number(step.measured_tok_s)} "
            f"| {_fmt_number(cb.output_tokens_per_sec if cb is not None else None)} "
        )
        if has_fcfs:
            fcfs = step.simulated_fcfs
            fcfs_value = "N/A" if fcfs is None else _fmt_number(fcfs.output_tokens_per_sec)
            row += f"| {fcfs_value} |"
        else:
            row += "|"
        lines.append(row)

    lines.extend(
        [
            "",
            "### Latency by Concurrency (MEASURED vs SIMULATED CB, ms)",
            "",
            "| Concurrency | MEASURED TTFT P50 | SIMULATED TTFT P50 | "
            "MEASURED TTFT P95 | SIMULATED TTFT P95 | MEASURED TPOT P50 | "
            "SIMULATED TPOT P50 | MEASURED E2E P95 | SIMULATED E2E P95 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for step in report.steps:
        cb = step.simulated_cb
        lines.append(
            f"| {step.concurrency} "
            f"| {_fmt_number(step.measured_ttft_p50_ms)} "
            f"| {_fmt_number(cb.ttft_p50_ms if cb is not None else None)} "
            f"| {_fmt_number(step.measured_ttft_p95_ms)} "
            f"| {_fmt_number(cb.ttft_p95_ms if cb is not None else None)} "
            f"| {_fmt_number(step.measured_tpot_p50_ms)} "
            f"| {_fmt_number(cb.tpot_p50_ms if cb is not None else None)} "
            f"| {_fmt_number(step.measured_e2e_p95_ms)} "
            f"| {_fmt_number(cb.e2e_p95_ms if cb is not None else None)} |"
        )

    delta_rows = [(step.concurrency, delta) for step in report.steps for delta in step.deltas]
    lines.extend(["", "### Per-Step Metric Deltas", ""])
    if not delta_rows:
        lines.append("No per-step metric deltas were recorded.")
    else:
        lines.extend(
            [
                "| Concurrency | Metric | MEASURED | SIMULATED (CB) | "
                "Δ (Sim - Meas) | Rel Error % | Rule Limit % | Gate |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for concurrency, delta in delta_rows:
            limit = _rule_limit(report.rules, delta.metric)
            lines.append(
                f"| {concurrency} "
                f"| {_md_text(delta.metric, api_key)} "
                f"| {_fmt_number(delta.measured)} "
                f"| {_fmt_number(delta.simulated)} "
                f"| {_fmt_number(delta.abs_diff)} "
                f"| {_fmt_number(delta.rel_error_pct)} "
                f"| {_limit_text(limit)} "
                f"| {_delta_gate(limit, delta.rel_error_pct)} |"
            )
    return lines


def render_parity_markdown(
    report: ParityReport,
    *,
    api_key: str | None = None,
) -> str:
    """Render a human-readable Real vs Sim parity report in Markdown with secret redaction."""
    rules = report.rules
    provenance = report.provenance
    gate_status = "PASS" if report.passed else "FAIL"
    temperature = "N/A" if provenance.temperature is None else str(provenance.temperature)
    cache_prompt = "N/A" if provenance.cache_prompt is None else str(provenance.cache_prompt)
    redacted_server_args = _redact_json_value(provenance.server_args, api_key)
    server_args_text = json.dumps(redacted_server_args, sort_keys=True, ensure_ascii=False)
    lines = [
        f"# {_md_text(report.title, api_key)}",
        "",
        "> **MEASURED** = real infer-bench trace · **SIMULATED** = llm_server "
        "analytical cost model (not hardware measurements).",
        "",
        "## Gate Status & Provenance",
        "",
        f"- Gate: **{gate_status}**",
        f"- Mode: `{_md_text(report.kind, api_key)}`",
        f"- Labels: **MEASURED** (`{_md_text(report.measured_source, api_key)}`) "
        f"vs **SIMULATED** (`{_md_text(report.simulated_source, api_key)}`)",
        f"- cost_model_version: `{_md_text(report.cost_model_version, api_key)}`",
        f"- Schema version: `{_md_text(report.schema_version, api_key)}`",
        f"- Trace source: `{_md_text(provenance.source, api_key)}`",
        f"- Runtime: `{_md_text(provenance.runtime, api_key)}`",
        f"- Model: `{_md_text(provenance.model, api_key)}`",
        f"- Model SHA-256: `{_md_text(provenance.model_sha256 or 'N/A', api_key)}`",
        f"- TTFT mode: `{_md_text(provenance.ttft_mode, api_key)}`",
        f"- Temperature: `{_md_text(temperature, api_key)}`",
        f"- Cache prompt: `{_md_text(cache_prompt, api_key)}`",
        f"- Server args: `{_md_text(server_args_text, api_key)}`",
    ]
    if report.measured_report is not None:
        lines.append(
            f"- Measured target URL: `{_md_text(report.measured_report.target_url, api_key)}`"
        )

    if report.kind == "single":
        lines.extend([""])
        lines.extend(_render_single_markdown(report, api_key))
    else:
        lines.extend([""])
        lines.extend(_render_ladder_markdown(report, api_key))

    lines.extend(["", "## Parity Rules", ""])
    enabled_rules = [
        (attr_name, metric, getattr(rules, attr_name))
        for attr_name, metric in _RULE_METRICS
        if getattr(rules, attr_name) is not None
    ]
    if not enabled_rules:
        lines.append("- No parity thresholds enabled.")
    else:
        for attr_name, metric, limit in enabled_rules:
            lines.append(
                f"- {_md_text(metric, api_key)} (`{attr_name}`): ±{_fmt_number(float(limit))}%"
            )

    lines.extend(["", "## Failures", ""])
    if report.failures:
        for failure in report.failures:
            lines.append(f"- {_md_text(failure, api_key)}")
    elif not report.passed:
        lines.append("No failure details were recorded in the report.")
    else:
        lines.append("No failures.")

    if report.notes:
        lines.extend(["", "## Notes", ""])
        for note in report.notes:
            lines.append(f"- {_md_text(note, api_key)}")

    markdown = "\n".join(lines) + "\n"
    return _redact_text(markdown, api_key)


def write_parity_artifacts(
    report: ParityReport,
    out_dir: str | Path,
    *,
    api_key: str | None = None,
) -> tuple[Path, Path]:
    """Write parity.json and parity.md into out_dir and return their paths."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "parity.json"
    md_path = output_dir / "parity.md"

    redacted_payload = _redact_json_value(report.to_dict(), api_key)
    json_text = json.dumps(
        redacted_payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    json_text = _redact_text(json_text, api_key) + "\n"
    markdown_text = render_parity_markdown(report, api_key=api_key)

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(markdown_text, encoding="utf-8")
    return json_path, md_path
