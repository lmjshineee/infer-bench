"""Closed-loop llm_server cost model calibrator with holdout validation (V8B)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from infer_bench.schemas import (
    BenchmarkTrace,
    CalibrationMetricScore,
    CalibrationParamChange,
    CalibrationReport,
    ParityReport,
    ParityRules,
    ParityStepComparison,
    SimSummarySnapshot,
)
from infer_bench.sim_bridge import (
    ALLOWED_COST_MODEL_KEYS,
    build_ladder_parity_report,
    render_parity_markdown,
    run_llm_server_replay,
    trace_to_sim_requests,
)

CALIBRATION_SCHEMA_VERSION = "1.0"
ALLOWED_COST_KEYS = ALLOWED_COST_MODEL_KEYS
DEFAULT_OBJECTIVE_METRICS = (
    "output_tokens_per_sec",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "e2e_p95_ms",
)
DEFAULT_TUNABLE_PARAMS = (
    "decodeFlopsPerSecond",
    "decodeMsPerRequest",
    "decodeBaseMs",
    "prefillBaseMs",
    "prefillMsPerToken",
    "stepOverheadMs",
)

VALID_OBJECTIVE_METRICS = (
    "makespan_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "e2e_p95_ms",
    "output_tokens_per_sec",
)

_VALID_OBJECTIVE_METRIC_SET = frozenset(VALID_OBJECTIVE_METRICS)
_POSITIVE_COST_KEYS = frozenset(
    {
        "prefillMsPerToken",
        "decodeMsPerRequest",
        "decodeFlopsPerRequest",
        "decodeFlopsPerSecond",
    }
)
_FLOPS_PAIR = ("decodeFlopsPerRequest", "decodeFlopsPerSecond")
_RULE_FIELDS = (
    "max_makespan_err_pct",
    "max_ttft_p50_err_pct",
    "max_ttft_p95_err_pct",
    "max_tpot_p50_err_pct",
    "max_e2e_p95_err_pct",
    "max_throughput_err_pct",
)


class _SearchBudgetExhausted(Exception):
    """Internal signal that the optimization evaluation budget has been consumed."""


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_positive_int(value: object, name: str) -> int:
    if not _is_positive_int(value):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)  # type: ignore[arg-type]


def _require_positive_number(value: object, name: str) -> float:
    if not _is_finite_number(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


def _validate_concurrency_values(
    values: object,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[int]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of positive integers")
    if not values:
        if allow_empty:
            return []
        raise ValueError(f"{name} must not be empty")
    seen: set[int] = set()
    normalized: list[int] = []
    for item in values:
        if not _is_positive_int(item):
            raise ValueError(f"{name} must contain only positive integers, got {item!r}")
        concurrency = int(item)
        if concurrency in seen:
            raise ValueError(f"{name} must not contain duplicates, got {concurrency}")
        seen.add(concurrency)
        normalized.append(concurrency)
    normalized.sort()
    return normalized


def _validate_objective_metrics(objective_metrics: object) -> tuple[str, ...]:
    if isinstance(objective_metrics, str | bytes) or not isinstance(
        objective_metrics, Sequence
    ):
        raise ValueError("objective_metrics must be a non-empty sequence of metric names")
    if not objective_metrics:
        raise ValueError("objective_metrics must not be empty")
    normalized: list[str] = []
    for metric in objective_metrics:
        if not isinstance(metric, str) or metric not in _VALID_OBJECTIVE_METRIC_SET:
            raise ValueError(
                f"unsupported objective metric {metric!r}; allowed: {VALID_OBJECTIVE_METRICS}"
            )
        normalized.append(metric)
    return tuple(normalized)


def _validate_cost_mapping(cost: object, *, label: str = "base_cost") -> dict[str, float]:
    if not isinstance(cost, Mapping):
        raise ValueError(f"{label} must be a mapping of cost model keys to numbers")
    normalized: dict[str, float] = {}
    for key, raw_value in cost.items():
        if not isinstance(key, str) or key not in ALLOWED_COST_KEYS:
            raise ValueError(
                f"{label} contains unsupported cost key {key!r}; allowed: {ALLOWED_COST_KEYS}"
            )
        if not _is_finite_number(raw_value):
            raise ValueError(
                f"{label}[{key!r}] must be a finite number, got {raw_value!r}"
            )
        value = float(raw_value)
        if key in _POSITIVE_COST_KEYS:
            if value <= 0.0:
                raise ValueError(f"{label}[{key!r}] must be > 0, got {raw_value!r}")
        elif value < 0.0:
            raise ValueError(f"{label}[{key!r}] must be >= 0, got {raw_value!r}")
        normalized[key] = value
    first_flops, second_flops = _FLOPS_PAIR
    if (first_flops in normalized) != (second_flops in normalized):
        raise ValueError(
            f"{label} must set {first_flops} and {second_flops} together (or omit both)"
        )
    return normalized


def _validate_rules(rules: ParityRules | None) -> None:
    if rules is None:
        return
    if not isinstance(rules, ParityRules):
        raise ValueError("rules must be a ParityRules instance or None")
    for field_name in _RULE_FIELDS:
        limit = getattr(rules, field_name)
        if limit is None:
            continue
        if not _is_finite_number(limit) or float(limit) < 0.0:
            raise ValueError(
                f"ParityRules.{field_name} must be a non-negative finite number, "
                f"got {limit!r}"
            )


def _scale_cost_value(key: str, current: float, ratio: float) -> float | None:
    candidate = current * ratio
    if not math.isfinite(candidate):
        return None
    if candidate == current:
        return None
    if key in _POSITIVE_COST_KEYS:
        return candidate if candidate > 0.0 else None
    return candidate if candidate >= 0.0 else None


def _cost_cache_key(cost: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((key, float(cost[key])) for key in sorted(cost))


def _replay_and_build_parity(
    traces: Mapping[int, BenchmarkTrace],
    requests_by_concurrency: Mapping[int, list[dict[str, Any]]],
    *,
    cost: Mapping[str, float],
    profile: str,
    llm_server_dir: str | Path,
    replay_cmd: Sequence[str] | None,
    timeout_s: float,
    max_batch_size: int,
    prefill_chunk_size: int,
    max_num_batched_tokens: int,
    kv_blocks: int,
    block_size: int,
    rules: ParityRules | None,
    title: str | None,
) -> ParityReport:
    step_sim_runs: dict[int, dict[str, SimSummarySnapshot]] = {}
    for concurrency in sorted(traces):
        step_sim_runs[concurrency] = run_llm_server_replay(
            requests_by_concurrency[concurrency],
            llm_server_dir=llm_server_dir,
            profile=profile,
            max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_blocks=kv_blocks,
            block_size=block_size,
            cost_overrides=cost,
            replay_cmd=replay_cmd,
            timeout_s=timeout_s,
        )
    return build_ladder_parity_report(traces, step_sim_runs, title=title, rules=rules)


def _score_for_ladder(
    parity: ParityReport,
    *,
    fit_concurrencies: Sequence[int],
    holdout_concurrencies: Sequence[int],
    objective_metrics: Sequence[str],
) -> CalibrationMetricScore:
    fit_score = score_parity_report(
        parity,
        concurrencies=fit_concurrencies,
        objective_metrics=objective_metrics,
    )
    holdout_mape: float | None = None
    if holdout_concurrencies:
        holdout_mape = score_parity_report(
            parity,
            concurrencies=holdout_concurrencies,
            objective_metrics=objective_metrics,
        ).fit_mape_pct
    overall_score = score_parity_report(
        parity,
        concurrencies=None,
        objective_metrics=objective_metrics,
    )
    return CalibrationMetricScore(
        fit_mape_pct=fit_score.fit_mape_pct,
        holdout_mape_pct=holdout_mape,
        max_abs_err_pct=overall_score.max_abs_err_pct,
    )


def _optimize_fit_cost(
    fit_traces: Mapping[int, BenchmarkTrace],
    fit_requests: Mapping[int, list[dict[str, Any]]],
    fit_concurrencies: Sequence[int],
    *,
    initial_cost: Mapping[str, float],
    initial_fit_score: CalibrationMetricScore,
    tunable_params: Sequence[str],
    objective_metrics: Sequence[str],
    max_evaluations: int,
    profile: str,
    llm_server_dir: str | Path,
    replay_cmd: Sequence[str] | None,
    timeout_s: float,
    max_batch_size: int,
    prefill_chunk_size: int,
    max_num_batched_tokens: int,
    kv_blocks: int,
    block_size: int,
) -> tuple[dict[str, float], CalibrationMetricScore, int]:
    """Coordinate log-scale search over fit-only traces; holdout data is never referenced."""
    evaluations = 0
    best_cost = {key: float(value) for key, value in initial_cost.items()}
    best_score = initial_fit_score
    visit_counts: dict[str, int] = {}
    cache: dict[tuple[tuple[str, float], ...], CalibrationMetricScore] = {
        _cost_cache_key(initial_cost): initial_fit_score
    }

    def evaluate(candidate: Mapping[str, float]) -> CalibrationMetricScore:
        nonlocal evaluations, best_cost, best_score
        key = _cost_cache_key(candidate)
        cached = cache.get(key)
        if cached is not None:
            return cached
        if evaluations >= max_evaluations:
            raise _SearchBudgetExhausted
        evaluations += 1
        parity = _replay_and_build_parity(
            fit_traces,
            fit_requests,
            cost=candidate,
            profile=profile,
            llm_server_dir=llm_server_dir,
            replay_cmd=replay_cmd,
            timeout_s=timeout_s,
            max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_blocks=kv_blocks,
            block_size=block_size,
            rules=None,
            title=None,
        )
        score = score_parity_report(
            parity,
            concurrencies=fit_concurrencies,
            objective_metrics=objective_metrics,
        )
        cache[key] = score
        if score.fit_mape_pct < best_score.fit_mape_pct:
            best_cost = {name: float(value) for name, value in candidate.items()}
            best_score = score
        return score

    def evaluate_ratio(
        key: str,
        fixed_cost: Mapping[str, float],
        x0: float,
        ratio: float,
    ) -> float | None:
        candidate_value = _scale_cost_value(key, x0, ratio)
        if candidate_value is None:
            return None
        candidate = {name: float(value) for name, value in fixed_cost.items()}
        candidate[key] = candidate_value
        return evaluate(candidate).fit_mape_pct

    def golden_refine(
        key: str,
        fixed_cost: Mapping[str, float],
        x0: float,
        lo_ratio: float,
        hi_ratio: float,
        quota: int,
        start_evaluations: int,
    ) -> None:
        invphi = (math.sqrt(5.0) - 1.0) / 2.0
        lo = math.log(lo_ratio)
        hi = math.log(hi_ratio)
        c = hi - invphi * (hi - lo)
        d = lo + invphi * (hi - lo)
        fc: float | None = None
        fd: float | None = None
        iterations = 0
        while (
            evaluations - start_evaluations < quota
            and (hi - lo) > 1e-6
            and iterations < 24
        ):
            iterations += 1
            if fc is None:
                fc = evaluate_ratio(key, fixed_cost, x0, math.exp(c))
                if fc is None or evaluations - start_evaluations >= quota:
                    break
            if fd is None:
                fd = evaluate_ratio(key, fixed_cost, x0, math.exp(d))
                if fd is None:
                    break
            if fc <= fd:
                hi = d
                d = c
                fd = fc
                c = hi - invphi * (hi - lo)
                fc = None
            else:
                lo = c
                c = d
                fc = fd
                d = lo + invphi * (hi - lo)
                fd = None

    def optimize_parameter(key: str, quota: int) -> None:
        start_evaluations = evaluations
        fixed_cost = {name: float(value) for name, value in best_cost.items()}
        x0 = fixed_cost[key]
        f0 = best_score.fit_mape_pct
        if x0 <= 0.0:
            points: list[tuple[float, float]] = [(0.0, f0)]
            best_val = 0.0
            best_mape = f0
            for val in (1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                if evaluations - start_evaluations >= quota:
                    break
                candidate = dict(fixed_cost)
                candidate[key] = val
                score = evaluate(candidate)
                points.append((val, score.fit_mape_pct))
                if score.fit_mape_pct < best_mape:
                    best_mape = score.fit_mape_pct
                    best_val = val
                elif best_val > 0.0 and val > best_val:
                    break
            if best_val > 0.0 and evaluations - start_evaluations < quota:
                for _ in range(8):
                    if evaluations - start_evaluations >= quota:
                        break
                    if any(v > best_val for v, _ in points):
                        break
                    val = best_val * 2.0
                    candidate = dict(fixed_cost)
                    candidate[key] = val
                    score = evaluate(candidate)
                    points.append((val, score.fit_mape_pct))
                    if score.fit_mape_pct < best_mape:
                        best_mape = score.fit_mape_pct
                        best_val = val
                    else:
                        break
                if (
                    not any(0.0 < v < best_val for v, _ in points)
                    and evaluations - start_evaluations < quota
                ):
                    val = best_val * 0.5
                    candidate = dict(fixed_cost)
                    candidate[key] = val
                    score = evaluate(candidate)
                    points.append((val, score.fit_mape_pct))
                    if score.fit_mape_pct < best_mape:
                        best_mape = score.fit_mape_pct
                        best_val = val
                left_vals = [v for v, _ in points if 0.0 < v < best_val]
                right_vals = [v for v, _ in points if v > best_val]
                if left_vals and right_vals and evaluations - start_evaluations < quota:
                    golden_refine(
                        key,
                        fixed_cost,
                        1.0,
                        max(left_vals),
                        min(right_vals),
                        quota,
                        start_evaluations,
                    )
            return

        points: list[tuple[float, float]] = [(1.0, f0)]
        best_ratio = 1.0
        best_mape = f0
        visit = visit_counts.get(key, 0)
        visit_counts[key] = visit + 1
        if visit == 0:
            for direction in (1, -1):
                exponent = direction
                while evaluations - start_evaluations < quota and abs(exponent) <= 30:
                    ratio = 2.0 ** exponent
                    mape = evaluate_ratio(key, fixed_cost, x0, ratio)
                    if mape is None:
                        break
                    points.append((ratio, mape))
                    if mape < best_mape:
                        best_mape = mape
                        best_ratio = ratio
                        exponent += direction
                    else:
                        break
            if len(points) > 1 and all(mape == f0 for _, mape in points):
                return
            if best_mape >= f0 and evaluations - start_evaluations < quota:
                for ratio in (0.8, 1.25):
                    if evaluations - start_evaluations >= quota:
                        break
                    mape = evaluate_ratio(key, fixed_cost, x0, ratio)
                    if mape is None:
                        continue
                    points.append((ratio, mape))
                    if mape < best_mape:
                        best_mape = mape
                        best_ratio = ratio
        else:
            local_ratios = (0.9, 1.1, 0.8, 1.25, 0.95, 1.05, 0.975, 1.025)
            for ratio in local_ratios:
                if evaluations - start_evaluations >= quota:
                    break
                mape = evaluate_ratio(key, fixed_cost, x0, ratio)
                if mape is None:
                    continue
                points.append((ratio, mape))
                if mape < best_mape:
                    best_mape = mape
                    best_ratio = ratio
            if len(points) > 1 and all(mape == f0 for _, mape in points):
                return

        for _ in range(16):
            if evaluations - start_evaluations >= quota:
                break
            left_missing = not any(ratio < best_ratio for ratio, _ in points)
            right_missing = not any(ratio > best_ratio for ratio, _ in points)
            if not left_missing and not right_missing:
                break
            ratio = best_ratio * (1.5 if right_missing else 1.0 / 1.5)
            mape = evaluate_ratio(key, fixed_cost, x0, ratio)
            if mape is None:
                break
            points.append((ratio, mape))
            if mape < best_mape:
                best_mape = mape
                best_ratio = ratio

        left_bounds = [ratio for ratio, _ in points if ratio < best_ratio]
        right_bounds = [ratio for ratio, _ in points if ratio > best_ratio]
        if left_bounds and right_bounds and evaluations - start_evaluations < quota:
            golden_refine(
                key,
                fixed_cost,
                x0,
                max(left_bounds),
                min(right_bounds),
                quota,
                start_evaluations,
            )

    for sweep in range(6):
        if evaluations >= max_evaluations or best_score.fit_mape_pct <= 1e-4:
            break
        sweep_start_mape = best_score.fit_mape_pct
        remaining_budget = max_evaluations - evaluations
        if sweep == 0 and remaining_budget >= len(tunable_params) * 2:
            sweep_budget = max(len(tunable_params), (remaining_budget * 3) // 5)
        else:
            sweep_budget = remaining_budget
        sweep_start_evaluations = evaluations
        for index, param in enumerate(tunable_params):
            if evaluations >= max_evaluations:
                break
            remaining_params = len(tunable_params) - index
            remaining_sweep_budget = max(
                1,
                sweep_budget - (evaluations - sweep_start_evaluations),
            )
            quota = max(1, remaining_sweep_budget // remaining_params)
            try:
                optimize_parameter(param, quota)
            except _SearchBudgetExhausted:
                break
        if evaluations >= max_evaluations or best_score.fit_mape_pct <= 1e-4:
            break
        if sweep_start_mape - best_score.fit_mape_pct <= 1e-4:
            break

    return best_cost, best_score, evaluations


def split_fit_holdout_concurrencies(
    concurrencies: Sequence[int],
    *,
    holdout_concurrencies: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Split sorted ladder concurrencies into disjoint fit and holdout subsets."""
    normalized = _validate_concurrency_values(concurrencies, "concurrencies")
    if holdout_concurrencies is None:
        if len(normalized) < 4:
            return normalized, []
        holdout = [normalized[i] for i in range(1, len(normalized) - 1, 2)]
    else:
        holdout = _validate_concurrency_values(
            holdout_concurrencies,
            "holdout_concurrencies",
            allow_empty=True,
        )
        known = set(normalized)
        missing = [item for item in holdout if item not in known]
        if missing:
            raise ValueError(
                f"holdout_concurrencies must be a subset of concurrencies; "
                f"unknown: {missing}"
            )
    holdout_set = set(holdout)
    fit = [item for item in normalized if item not in holdout_set]
    if not fit:
        raise ValueError(
            "holdout_concurrencies must leave at least one fit concurrency"
        )
    return fit, holdout


def score_parity_report(
    parity: ParityReport,
    *,
    concurrencies: Sequence[int] | None = None,
    objective_metrics: Sequence[str] = DEFAULT_OBJECTIVE_METRICS,
) -> CalibrationMetricScore:
    """Compute MAPE and max absolute percentage error across selected ladder concurrencies."""
    if not isinstance(parity, ParityReport):
        raise ValueError("parity must be a ParityReport instance")
    metrics = _validate_objective_metrics(objective_metrics)
    if not parity.steps:
        raise ValueError("parity.steps must not be empty")

    steps_by_concurrency: dict[int, ParityStepComparison] = {}
    for step in parity.steps:
        if not _is_positive_int(step.concurrency):
            raise ValueError(
                f"parity step concurrency must be a positive integer, got {step.concurrency!r}"
            )
        if step.concurrency in steps_by_concurrency:
            raise ValueError(
                f"parity.steps contains duplicate concurrency {step.concurrency}"
            )
        steps_by_concurrency[step.concurrency] = step

    if concurrencies is None:
        selected = sorted(steps_by_concurrency)
    else:
        selected = _validate_concurrency_values(concurrencies, "concurrencies")
        missing = [item for item in selected if item not in steps_by_concurrency]
        if missing:
            raise ValueError(f"parity.steps is missing concurrencies: {missing}")

    abs_errors: list[float] = []
    for concurrency in selected:
        step = steps_by_concurrency[concurrency]
        deltas_by_metric = {}
        for delta in step.deltas:
            if delta.metric in deltas_by_metric:
                raise ValueError(
                    f"duplicate metric {delta.metric!r} at concurrency {concurrency}"
                )
            deltas_by_metric[delta.metric] = delta
        for metric in metrics:
            delta = deltas_by_metric.get(metric)
            if delta is None:
                raise ValueError(
                    f"missing metric {metric!r} at concurrency {concurrency}"
                )
            rel_error = delta.rel_error_pct
            if not _is_finite_number(rel_error):
                raise ValueError(
                    f"rel_error_pct for {metric!r} at concurrency {concurrency} "
                    f"must be finite, got {rel_error!r}"
                )
            abs_errors.append(abs(float(rel_error)))

    return CalibrationMetricScore(
        fit_mape_pct=sum(abs_errors) / len(abs_errors),
        holdout_mape_pct=None,
        max_abs_err_pct=max(abs_errors),
    )


def render_ts_cost_profile_snippet(
    profile_id: str,
    label: str,
    cost: Mapping[str, float],
    *,
    provenance_device: str = "Local measured device",
    provenance_model: str = "Measured model",
    provenance_runtime: str = "llama-server",
    provenance_source: str = "reports/v8_calibration/calibration.md",
    limitations: Sequence[str] = (),
) -> str:
    """Render a TypeScript CostProfile literal snippet suitable for llm_server cost-profiles.ts."""
    if not isinstance(profile_id, str):
        raise ValueError("profile_id must be a string")
    if not isinstance(label, str):
        raise ValueError("label must be a string")
    for field_name, field_value in (
        ("provenance_device", provenance_device),
        ("provenance_model", provenance_model),
        ("provenance_runtime", provenance_runtime),
        ("provenance_source", provenance_source),
    ):
        if not isinstance(field_value, str):
            raise ValueError(f"{field_name} must be a string")
    if isinstance(limitations, str | bytes) or not isinstance(limitations, Sequence):
        raise ValueError("limitations must be a sequence of strings")
    for item in limitations:
        if not isinstance(item, str):
            raise ValueError(f"limitations items must be strings, got {item!r}")
    normalized_cost = _validate_cost_mapping(cost, label="cost")

    def ts_string(value: str) -> str:
        encoded = json.dumps(value, ensure_ascii=False)
        return encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    def ts_number(value: float) -> str:
        return json.dumps(float(value), allow_nan=False)

    lines = [
        "{",
        f"  id: {ts_string(profile_id)},",
        f"  label: {ts_string(label)},",
        "  cost: {",
    ]
    for key, value in normalized_cost.items():
        lines.append(f"    {key}: {ts_number(value)},")
    lines.extend(
        [
            "  },",
            "  provenance: {",
            f"    device: {ts_string(provenance_device)},",
            f"    model: {ts_string(provenance_model)},",
            f"    runtime: {ts_string(provenance_runtime)},",
            f"    source: {ts_string(provenance_source)},",
            "  },",
        ]
    )
    if limitations:
        lines.append("  limitations: [")
        for item in limitations:
            lines.append(f"    {ts_string(item)},")
        lines.append("  ],")
    else:
        lines.append("  limitations: [],")
    lines.append("}")
    return "\n".join(lines)


def calibrate_cost_model(
    step_traces: Mapping[int, BenchmarkTrace],
    *,
    llm_server_dir: str | Path,
    base_profile: str = "measured-m5-q4-0.5b",
    base_cost: Mapping[str, float],
    calibrated_profile_id: str = "calibrated-v8",
    holdout_concurrencies: Sequence[int] | None = None,
    tunable_params: Sequence[str] = DEFAULT_TUNABLE_PARAMS,
    objective_metrics: Sequence[str] = DEFAULT_OBJECTIVE_METRICS,
    max_evaluations: int = 40,
    max_batch_size: int = 8,
    prefill_chunk_size: int = 512,
    max_num_batched_tokens: int = 4096,
    kv_blocks: int = 2048,
    block_size: int = 16,
    rules: ParityRules | None = None,
    title: str | None = None,
    replay_cmd: Sequence[str] | None = None,
    timeout_s: float = 60.0,
) -> CalibrationReport:
    """Fit llm_server cost parameters strictly on fit_concurrencies and verify on holdout."""
    if not isinstance(step_traces, Mapping) or not step_traces:
        raise ValueError("step_traces must be a non-empty mapping of concurrency to trace")
    normalized_traces: dict[int, BenchmarkTrace] = {}
    for concurrency, trace in step_traces.items():
        if not _is_positive_int(concurrency):
            raise ValueError(
                f"step_traces concurrency must be a positive integer, got {concurrency!r}"
            )
        if not isinstance(trace, BenchmarkTrace):
            raise ValueError(
                f"step_traces[{concurrency}] must be a BenchmarkTrace, got {type(trace).__name__}"
            )
        normalized_traces[int(concurrency)] = trace

    resolved_base_profile = _require_non_empty_string(base_profile, "base_profile")
    resolved_calibrated_profile_id = _require_non_empty_string(
        calibrated_profile_id, "calibrated_profile_id"
    )
    normalized_base_cost = _validate_cost_mapping(base_cost, label="base_cost")

    if isinstance(tunable_params, str | bytes) or not isinstance(tunable_params, Sequence):
        raise ValueError("tunable_params must be a non-empty sequence of cost keys")
    if not tunable_params:
        raise ValueError("tunable_params must not be empty")
    normalized_tunable: list[str] = []
    seen_tunable: set[str] = set()
    for param in tunable_params:
        if not isinstance(param, str):
            raise ValueError(f"tunable_params items must be strings, got {param!r}")
        if param not in ALLOWED_COST_KEYS:
            raise ValueError(
                f"unsupported tunable parameter {param!r}; allowed: {ALLOWED_COST_KEYS}"
            )
        if param not in normalized_base_cost:
            raise ValueError(f"tunable parameter {param!r} must be present in base_cost")
        if param in seen_tunable:
            raise ValueError(f"tunable_params must not contain duplicates, got {param!r}")
        seen_tunable.add(param)
        normalized_tunable.append(param)

    if not _is_positive_int(max_evaluations):
        raise ValueError(
            f"max_evaluations must be a positive integer, got {max_evaluations!r}"
        )
    resolved_max_batch_size = _require_positive_int(max_batch_size, "max_batch_size")
    resolved_prefill_chunk_size = _require_positive_int(
        prefill_chunk_size, "prefill_chunk_size"
    )
    resolved_max_num_batched_tokens = _require_positive_int(
        max_num_batched_tokens, "max_num_batched_tokens"
    )
    if resolved_max_num_batched_tokens < resolved_max_batch_size:
        raise ValueError(
            "max_num_batched_tokens must be >= max_batch_size so every running request can decode"
        )
    resolved_kv_blocks = _require_positive_int(kv_blocks, "kv_blocks")
    resolved_block_size = _require_positive_int(block_size, "block_size")
    resolved_timeout_s = _require_positive_number(timeout_s, "timeout_s")
    metrics = _validate_objective_metrics(objective_metrics)
    _validate_rules(rules)

    fit_concurrencies, resolved_holdout = split_fit_holdout_concurrencies(
        sorted(normalized_traces),
        holdout_concurrencies=holdout_concurrencies,
    )
    resolved_title = (
        f"V8 Cost Model Calibration · {resolved_base_profile} → "
        f"{resolved_calibrated_profile_id}"
        if title is None
        else str(title)
    )

    all_requests: dict[int, list[dict[str, Any]]] = {
        concurrency: trace_to_sim_requests(normalized_traces[concurrency])
        for concurrency in sorted(normalized_traces)
    }

    before_parity = _replay_and_build_parity(
        normalized_traces,
        all_requests,
        cost=normalized_base_cost,
        profile=resolved_base_profile,
        llm_server_dir=llm_server_dir,
        replay_cmd=replay_cmd,
        timeout_s=resolved_timeout_s,
        max_batch_size=resolved_max_batch_size,
        prefill_chunk_size=resolved_prefill_chunk_size,
        max_num_batched_tokens=resolved_max_num_batched_tokens,
        kv_blocks=resolved_kv_blocks,
        block_size=resolved_block_size,
        rules=rules,
        title=f"{resolved_title} (Before)",
    )
    before_score = _score_for_ladder(
        before_parity,
        fit_concurrencies=fit_concurrencies,
        holdout_concurrencies=resolved_holdout,
        objective_metrics=metrics,
    )

    fit_traces = {
        concurrency: normalized_traces[concurrency] for concurrency in fit_concurrencies
    }
    fit_requests = {
        concurrency: all_requests[concurrency] for concurrency in fit_concurrencies
    }
    initial_fit_score = score_parity_report(
        before_parity,
        concurrencies=fit_concurrencies,
        objective_metrics=metrics,
    )
    calibrated_cost, _, evaluations = _optimize_fit_cost(
        fit_traces,
        fit_requests,
        fit_concurrencies,
        initial_cost=normalized_base_cost,
        initial_fit_score=initial_fit_score,
        tunable_params=normalized_tunable,
        objective_metrics=metrics,
        max_evaluations=int(max_evaluations),
        profile=resolved_base_profile,
        llm_server_dir=llm_server_dir,
        replay_cmd=replay_cmd,
        timeout_s=resolved_timeout_s,
        max_batch_size=resolved_max_batch_size,
        prefill_chunk_size=resolved_prefill_chunk_size,
        max_num_batched_tokens=resolved_max_num_batched_tokens,
        kv_blocks=resolved_kv_blocks,
        block_size=resolved_block_size,
    )

    after_parity = _replay_and_build_parity(
        normalized_traces,
        all_requests,
        cost=calibrated_cost,
        profile=resolved_base_profile,
        llm_server_dir=llm_server_dir,
        replay_cmd=replay_cmd,
        timeout_s=resolved_timeout_s,
        max_batch_size=resolved_max_batch_size,
        prefill_chunk_size=resolved_prefill_chunk_size,
        max_num_batched_tokens=resolved_max_num_batched_tokens,
        kv_blocks=resolved_kv_blocks,
        block_size=resolved_block_size,
        rules=rules,
        title=f"{resolved_title} (After)",
    )
    after_score = _score_for_ladder(
        after_parity,
        fit_concurrencies=fit_concurrencies,
        holdout_concurrencies=resolved_holdout,
        objective_metrics=metrics,
    )

    param_changes: list[CalibrationParamChange] = []
    for name in normalized_tunable:
        before_value = normalized_base_cost[name]
        after_value = float(calibrated_cost[name])
        rel_change = (
            None
            if before_value == 0.0
            else (after_value - before_value) / before_value * 100.0
        )
        param_changes.append(
            CalibrationParamChange(
                name=name,
                before=before_value,
                after=after_value,
                rel_change_pct=rel_change,
            )
        )

    has_active_rules = rules is not None and any(
        getattr(rules, field) is not None for field in _RULE_FIELDS
    )
    passed = (
        after_parity.passed
        if has_active_rules
        else after_score.fit_mape_pct <= before_score.fit_mape_pct
    )
    provenance = after_parity.provenance
    ts_profile_snippet = render_ts_cost_profile_snippet(
        resolved_calibrated_profile_id,
        f"Calibrated {provenance.model or resolved_base_profile}",
        calibrated_cost,
        provenance_model=provenance.model or "Measured model",
        provenance_runtime=provenance.runtime or "llama-server",
        provenance_source="reports/v8_calibration/calibration.md",
        limitations=(
            "Fitted to measured concurrency ladder traces; re-check when model, "
            "quantization, runtime, or hardware changes.",
            "Holdout-validated on the configured ladder only; not a hardware ranking.",
        ),
    )
    notes = [
        f"Fit concurrencies: {fit_concurrencies}; holdout concurrencies: "
        f"{resolved_holdout}.",
        "Phase 2 optimization evaluated only fit concurrencies; holdout concurrencies "
        "were replayed only at baseline and after parameters were frozen.",
        f"Optimization evaluations used: {evaluations}/{int(max_evaluations)}.",
    ]
    return CalibrationReport(
        schema_version=CALIBRATION_SCHEMA_VERSION,
        title=resolved_title,
        base_profile=resolved_base_profile,
        calibrated_profile_id=resolved_calibrated_profile_id,
        measured_source="measured",
        simulated_source="llm_server",
        provenance=provenance,
        fit_concurrencies=list(fit_concurrencies),
        holdout_concurrencies=list(resolved_holdout),
        objective_metrics=list(metrics),
        evaluations=evaluations,
        passed=passed,
        rules=after_parity.rules,
        before_score=before_score,
        after_score=after_score,
        base_cost=dict(normalized_base_cost),
        calibrated_cost=dict(calibrated_cost),
        param_changes=param_changes,
        before_parity=before_parity,
        after_parity=after_parity,
        ts_profile_snippet=ts_profile_snippet,
        failures=list(after_parity.failures),
        notes=notes,
    )


def _redact_text(text: str, api_key: str | None) -> str:
    if not api_key:
        return text
    variants = {
        api_key,
        json.dumps(api_key, ensure_ascii=False)[1:-1],
        json.dumps(api_key, ensure_ascii=True)[1:-1],
    }
    redacted = text
    for variant in sorted((item for item in variants if item), key=len, reverse=True):
        redacted = redacted.replace(variant, "***")
    return redacted


def _redact_json_value(value: Any, api_key: str | None) -> Any:
    if not api_key:
        return value
    if isinstance(value, str):
        return _redact_text(value, api_key)
    if isinstance(value, Mapping):
        return {
            _redact_text(str(key), api_key): _redact_json_value(item, api_key)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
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


def _validate_api_key(api_key: object) -> str | None:
    if api_key is None:
        return None
    if not isinstance(api_key, str):
        raise ValueError("api_key must be a string or None")
    return api_key


def render_calibration_markdown(
    report: CalibrationReport,
    *,
    api_key: str | None = None,
) -> str:
    """Render a human-readable Markdown summary of a CalibrationReport."""
    if not isinstance(report, CalibrationReport):
        raise ValueError("report must be a CalibrationReport instance")
    secret = _validate_api_key(api_key)
    provenance = report.provenance
    gate = "PASS" if report.passed else "FAIL"
    redacted_server_args = _redact_json_value(provenance.server_args, secret)
    server_args_text = json.dumps(redacted_server_args, sort_keys=True, ensure_ascii=False)
    fit_text = ", ".join(str(item) for item in report.fit_concurrencies) or "none"
    holdout_text = (
        ", ".join(str(item) for item in report.holdout_concurrencies) or "none"
    )
    lines = [
        f"# {_md_text(report.title, secret)}",
        "",
        "> **MEASURED** = real infer-bench trace · **SIMULATED** = llm_server "
        "analytical cost model (not hardware measurements).",
        "",
        "## Calibration Summary",
        "",
        f"- Gate: **{gate}**",
        f"- Base profile: `{_md_text(report.base_profile, secret)}` → "
        f"calibrated profile: `{_md_text(report.calibrated_profile_id, secret)}`",
        f"- Fit concurrencies: `{_md_text(fit_text, secret)}`",
        f"- Holdout concurrencies: `{_md_text(holdout_text, secret)}`",
        f"- Objective metrics: `{_md_text(', '.join(report.objective_metrics), secret)}`",
        f"- Optimization evaluations: `{report.evaluations}`",
        f"- fit_mape_pct: before `{_fmt_number(report.before_score.fit_mape_pct)}` → "
        f"after `{_fmt_number(report.after_score.fit_mape_pct)}`",
        f"- holdout_mape_pct: before "
        f"`{_fmt_number(report.before_score.holdout_mape_pct)}` → after "
        f"`{_fmt_number(report.after_score.holdout_mape_pct)}`",
        f"- max_abs_err_pct: before `{_fmt_number(report.before_score.max_abs_err_pct)}` → "
        f"after `{_fmt_number(report.after_score.max_abs_err_pct)}`",
        "",
        "## Provenance",
        "",
        f"- Schema version: `{_md_text(report.schema_version, secret)}`",
        f"- Labels: **MEASURED** (`{_md_text(report.measured_source, secret)}`) vs "
        f"**SIMULATED** (`{_md_text(report.simulated_source, secret)}`)",
        f"- Trace source: `{_md_text(provenance.source, secret)}`",
        f"- Runtime: `{_md_text(provenance.runtime, secret)}`",
        f"- Model: `{_md_text(provenance.model, secret)}`",
        f"- Model SHA-256: `{_md_text(provenance.model_sha256 or 'N/A', secret)}`",
        f"- Server args: `{_md_text(server_args_text, secret)}`",
        "",
        "## Parameter Changes",
        "",
        "| Parameter | Before | After | Rel Change % |",
        "| --- | ---: | ---: | ---: |",
    ]
    if report.param_changes:
        for change in report.param_changes:
            lines.append(
                f"| {_md_text(change.name, secret)} "
                f"| {_fmt_number(change.before)} "
                f"| {_fmt_number(change.after)} "
                f"| {_fmt_number(change.rel_change_pct)} |"
            )
    else:
        lines.append("| No parameter changes recorded. | - | - | - |")

    lines.extend(
        [
            "",
            "## Before Calibration Parity (MEASURED vs SIMULATED)",
            "",
            render_parity_markdown(report.before_parity, api_key=secret).strip(),
            "",
            "## After Calibration Parity (MEASURED vs SIMULATED)",
            "",
            render_parity_markdown(report.after_parity, api_key=secret).strip(),
            "",
            "## TypeScript CostProfile Snippet",
            "",
            "```ts",
            _redact_text(report.ts_profile_snippet, secret),
            "```",
            "",
            "## Failures",
            "",
        ]
    )
    if report.failures:
        lines.extend(f"- {_md_text(item, secret)}" for item in report.failures)
    else:
        lines.append("No failures.")
    if report.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {_md_text(item, secret)}" for item in report.notes)
    return _redact_text("\n".join(lines) + "\n", secret)


def write_calibration_artifacts(
    report: CalibrationReport,
    out_dir: str | Path,
    *,
    api_key: str | None = None,
) -> tuple[Path, Path]:
    """Write calibration.json and calibration.md to out_dir with secret redaction."""
    if not isinstance(report, CalibrationReport):
        raise ValueError("report must be a CalibrationReport instance")
    secret = _validate_api_key(api_key)
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "calibration.json"
    md_path = output_dir / "calibration.md"

    redacted_payload = _redact_json_value(report.to_dict(), secret)
    json_text = json.dumps(
        redacted_payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    json_text = _redact_text(json_text, secret) + "\n"
    markdown_text = render_calibration_markdown(report, api_key=secret)

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(markdown_text, encoding="utf-8")
    return json_path, md_path
