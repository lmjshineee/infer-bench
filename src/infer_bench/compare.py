"""SLO regression comparator (T03).

Direction contract (SPEC §4): every value in ``CompareResult.deltas`` is signed so that a
**positive number always means "worse than baseline"**. That is why the throughput entry is
computed as ``(baseline - candidate) / baseline`` while the latency entries use
``(candidate - baseline) / baseline``: throughput falls when it regresses, latency rises.

``deltas`` keys (stable, always present):

* ``ttft_p95_pct``      -- TTFT P95 change in percent (positive == slower).
* ``itl_p95_pct``       -- ITL P95 change in percent (positive == slower).
* ``throughput_drop_pct`` -- ``output_tokens_per_sec`` change in percent
  (positive == drop/regression, negative == improvement).
* ``error_rate``        -- the *candidate* ``error_rate`` ratio (the gated absolute value).

``math.inf`` is used whenever the relative change is genuinely unbounded or unknown:
a zero baseline that the candidate moved away from, or a latency bucket missing on one
side. This keeps the gate fail-closed instead of raising ``ZeroDivisionError``.
"""

from __future__ import annotations

import math

from infer_bench.schemas import BenchmarkReport, CompareResult, CompareRules, LatencyStats

# Public delta keys: also consumed by the CLI summary table.
TTFT_P95_KEY = "ttft_p95_pct"
ITL_P95_KEY = "itl_p95_pct"
THROUGHPUT_KEY = "throughput_drop_pct"
ERROR_RATE_KEY = "error_rate"


def _pct_change(baseline: float, candidate: float) -> float:
    """Relative change ``(candidate - baseline) / baseline * 100`` without dividing by zero.

    A positive baseline gives the ordinary ratio. A zero (or nonsensical negative)
    baseline makes the ratio undefined, so an unbounded change in the direction of the
    movement is returned instead: ``+inf`` when the candidate grew, ``-inf`` when it
    shrank, ``0.0`` when nothing moved.
    """
    if baseline > 0.0:
        # Scale before dividing: the 100x multiply is exact for typical integer-ish
        # metrics, so a delta sitting exactly on a threshold compares as equal instead of
        # flipping on a last-bit rounding artefact.
        return (candidate - baseline) * 100.0 / baseline
    if candidate == baseline:
        return 0.0
    return math.inf if candidate > baseline else -math.inf


def _p95(stats: LatencyStats | None) -> float | None:
    return None if stats is None else float(stats.p95)


def _missing_stats_failure(
    label: str,
    baseline_stats: LatencyStats | None,
    candidate_stats: LatencyStats | None,
) -> str:
    missing = []
    if baseline_stats is None:
        missing.append("baseline")
    if candidate_stats is None:
        missing.append("candidate")
    sides = " and ".join(missing)
    return (
        f"{label}: cannot compare because the {sides} report has no latency stats "
        "(most likely every request failed); the gate fails closed"
    )


def _check_latency(
    label: str,
    field_name: str,
    baseline_stats: LatencyStats | None,
    candidate_stats: LatencyStats | None,
    threshold_pct: float,
    failures: list[str],
) -> float:
    """Compare one P95 latency bucket, append a readable failure, and return its delta."""
    if not math.isfinite(threshold_pct) or threshold_pct < 0.0:
        failures.append(
            f"{label}: invalid non-finite or negative threshold {threshold_pct!r} (fail-closed)"
        )
        return math.inf

    baseline_p95 = _p95(baseline_stats)
    candidate_p95 = _p95(candidate_stats)
    if baseline_p95 is None or candidate_p95 is None:
        failures.append(_missing_stats_failure(field_name, baseline_stats, candidate_stats))
        # Unknown relative change: treat as unbounded so callers never read it as "fine".
        return math.inf
    if not math.isfinite(baseline_p95) or not math.isfinite(candidate_p95):
        failures.append(
            f"{label}: non-finite latency value (baseline={baseline_p95}, "
            f"candidate={candidate_p95}); the gate fails closed"
        )
        return math.inf

    delta_pct = _pct_change(baseline_p95, candidate_p95)
    if math.isnan(delta_pct) or delta_pct > threshold_pct:
        failures.append(
            f"{label} regression: P95 {baseline_p95:.2f} ms -> {candidate_p95:.2f} ms "
            f"({_fmt_signed(delta_pct)}%, limit +{threshold_pct:.2f}%)"
        )
    return delta_pct


def _fmt_signed(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{value:+.2f}"


def compare_reports(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    rules: CompareRules,
) -> CompareResult:
    """Apply the SLO regression gate to two reports.

    A failure is recorded (and the gate fails) for each of:

    * TTFT P95 increase above ``rules.max_ttft_p95_pct``.
    * ITL P95 increase above ``rules.max_itl_p95_pct``.
    * ``output_tokens_per_sec`` drop above ``rules.max_throughput_drop_pct``
      (a throughput *increase* is never a failure; the sign is flipped accordingly).
    * ``candidate.error_rate`` above ``rules.max_error_rate``.
    * A latency bucket that is ``None`` on either side (nothing was measured, so the
      comparison cannot be proven green).

    Thresholds are treated as inclusive limits: a delta exactly at the limit passes,
    only a strictly larger one fails.
    """
    failures: list[str] = []
    deltas: dict[str, float] = {}

    deltas[TTFT_P95_KEY] = _check_latency(
        "TTFT P95",
        "ttft_ms",
        baseline.ttft_ms,
        candidate.ttft_ms,
        rules.max_ttft_p95_pct,
        failures,
    )
    deltas[ITL_P95_KEY] = _check_latency(
        "ITL P95",
        "itl_ms",
        baseline.itl_ms,
        candidate.itl_ms,
        rules.max_itl_p95_pct,
        failures,
    )

    baseline_tps = float(baseline.output_tokens_per_sec)
    candidate_tps = float(candidate.output_tokens_per_sec)
    if not math.isfinite(baseline_tps) or not math.isfinite(candidate_tps):
        throughput_drop_pct = math.inf
        deltas[THROUGHPUT_KEY] = throughput_drop_pct
        failures.append(
            f"throughput drop: non-finite throughput value (baseline={baseline_tps}, "
            f"candidate={candidate_tps}); the gate fails closed"
        )
    else:
        # Direction flip: a *decrease* in throughput is the regression, so negate the change.
        throughput_drop_pct = -_pct_change(baseline_tps, candidate_tps)
        if throughput_drop_pct == 0.0:
            # Normalise -0.0: it would otherwise render as "-0.00%" in reports and stdout.
            throughput_drop_pct = 0.0
        deltas[THROUGHPUT_KEY] = throughput_drop_pct
        if (
            not math.isfinite(rules.max_throughput_drop_pct)
            or rules.max_throughput_drop_pct < 0.0
            or math.isnan(throughput_drop_pct)
            or throughput_drop_pct > rules.max_throughput_drop_pct
        ):
            failures.append(
                f"throughput drop: {baseline_tps:.2f} tok/s -> {candidate_tps:.2f} tok/s "
                f"(-{throughput_drop_pct:.2f}%, limit -{rules.max_throughput_drop_pct:.2f}%)"
            )

    candidate_error_rate = float(candidate.error_rate)
    deltas[ERROR_RATE_KEY] = candidate_error_rate
    if (
        not math.isfinite(candidate_error_rate)
        or not math.isfinite(rules.max_error_rate)
        or rules.max_error_rate < 0.0
        or candidate_error_rate > rules.max_error_rate
    ):
        failures.append(
            f"error_rate regression: candidate {candidate_error_rate:.4f} > limit "
            f"{rules.max_error_rate:.4f} (baseline {float(baseline.error_rate):.4f})"
        )

    return CompareResult(passed=not failures, failures=failures, deltas=deltas)
