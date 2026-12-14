"""Latency percentiles and benchmark report aggregation (T02)."""

from __future__ import annotations

from collections import Counter

from infer_bench.schemas import BenchmarkReport, LatencyStats, RequestRecord

# Unknown failure bucket: a failed record must never be silently dropped, even if a caller
# forgot to set error_type.
UNKNOWN_ERROR_TYPE = "unknown"


def _percentile(ordered: list[float], pct: float) -> float:
    """Linear-interpolation percentile (the numpy/"inclusive" convention).

    ``rank = (n - 1) * pct / 100``; the result is interpolated between the two nearest
    order statistics, so p50 of an even-sized sample is the mean of the middle pair and
    p0/p100 are exactly min/max.
    """
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    if fraction == 0.0:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def compute_latency_stats(values: list[float]) -> LatencyStats | None:
    """Summarise latency samples, or ``None`` when there is nothing to summarise."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    return LatencyStats(
        count=count,
        mean=sum(ordered) / count,
        p50=_percentile(ordered, 50.0),
        p95=_percentile(ordered, 95.0),
        p99=_percentile(ordered, 99.0),
        min=ordered[0],
        max=ordered[-1],
    )


def aggregate_report(
    scenario_name: str,
    target_url: str,
    records: list[RequestRecord],
    duration_s: float,
) -> BenchmarkReport:
    """Aggregate per-request records into a report.

    Error-isolation hard rule (SPEC §5): only ``ok=True`` records contribute to
    ``ttft_ms`` / ``itl_ms`` / ``e2e_ms`` / ``output_tokens``. Failed records contribute
    exclusively to ``failed_requests``, ``error_rate`` and ``errors[error_type]``, so a
    partially-streamed failure can never pollute a latency percentile. ``rps`` is
    goodput (``completed_requests / duration_s``), never raw dispatch rate.
    """
    total_requests = len(records)

    # Single pass over the records: no intermediate succeeded/failed lists in the hot path.
    ttft_values: list[float] = []
    itl_values: list[float] = []
    e2e_values: list[float] = []
    output_tokens = 0
    completed_requests = 0
    errors: Counter[str] = Counter()
    for record in records:
        if not record.ok:
            errors[record.error_type or UNKNOWN_ERROR_TYPE] += 1
            continue
        completed_requests += 1
        ttft_ms = record.ttft_ms
        if ttft_ms is not None:
            ttft_values.append(float(ttft_ms))
        e2e_ms = record.e2e_ms
        if e2e_ms is not None:
            e2e_values.append(float(e2e_ms))
        for itl in record.itl_ms:
            itl_values.append(float(itl))
        output_tokens += record.output_tokens

    failed_requests = total_requests - completed_requests
    duration = max(float(duration_s), 0.0)
    # A zero (or negative) wall-clock duration cannot produce a meaningful rate; report 0
    # instead of raising ZeroDivisionError or inventing an infinite throughput.
    # V1A: rps is a *goodput* rate -- the same denominator as output_tokens_per_sec -- so a
    # run that mostly fails cannot advertise inflated throughput.
    rps = completed_requests / duration if duration > 0.0 else 0.0
    tokens_per_sec = output_tokens / duration if duration > 0.0 else 0.0

    return BenchmarkReport(
        scenario=scenario_name,
        target_url=target_url,
        total_requests=total_requests,
        completed_requests=completed_requests,
        failed_requests=failed_requests,
        error_rate=failed_requests / total_requests if total_requests else 0.0,
        duration_s=duration,
        rps=rps,
        output_tokens_per_sec=tokens_per_sec,
        ttft_ms=compute_latency_stats(ttft_values),
        itl_ms=compute_latency_stats(itl_values),
        e2e_ms=compute_latency_stats(e2e_values),
        errors=dict(sorted(errors.items())),
    )
