//! Per-request records, percentile math and report aggregation.
//!
//! The error-isolation hard rule (SPEC §5) lives here: only `ok = true` records may
//! contribute to `ttft_ms` / `itl_ms` / `e2e_ms` / `output_tokens`. Failed records
//! contribute exclusively to `failed_requests`, `error_rate` and `errors[error_type]`,
//! so a partially streamed failure can never pollute a latency percentile.

use std::collections::BTreeMap;

use crate::report::{BenchmarkReport, LatencyStats};

/// Bucket used when a failure was recorded without an explicit classification.
pub const UNKNOWN_ERROR_TYPE: &str = "unknown";

/// One measured request (successful or failed).
#[derive(Debug, Clone, PartialEq)]
pub struct RequestRecord {
    pub ok: bool,
    pub ttft_ms: Option<f64>,
    pub itl_ms: Vec<f64>,
    pub e2e_ms: Option<f64>,
    pub output_tokens: u64,
    pub error_type: Option<String>,
    pub status_code: Option<u16>,
}

impl RequestRecord {
    /// A completed request: `[DONE]` was observed and the stream was well-formed.
    pub fn success(
        ttft_ms: Option<f64>,
        itl_ms: Vec<f64>,
        e2e_ms: f64,
        output_tokens: u64,
        status_code: Option<u16>,
    ) -> Self {
        Self {
            ok: true,
            ttft_ms,
            itl_ms,
            e2e_ms: Some(e2e_ms),
            output_tokens,
            error_type: None,
            status_code,
        }
    }

    /// A failed request. All latency fields stay empty by construction.
    pub fn failure(error_type: impl Into<String>, status_code: Option<u16>) -> Self {
        Self {
            ok: false,
            ttft_ms: None,
            itl_ms: Vec::new(),
            e2e_ms: None,
            output_tokens: 0,
            error_type: Some(error_type.into()),
            status_code,
        }
    }
}

/// Linear-interpolation percentile (the numpy / "inclusive" convention).
///
/// `rank = (n - 1) * pct / 100`; the result is interpolated between the two nearest order
/// statistics, so the p50 of an even-sized sample is the mean of the middle pair and
/// p0 / p100 are exactly min / max. Identical to `metrics._percentile` in Python.
pub fn percentile(ordered: &[f64], pct: f64) -> f64 {
    debug_assert!(
        !ordered.is_empty(),
        "percentile of an empty sample is undefined"
    );
    if ordered.len() == 1 {
        return ordered[0];
    }
    let rank = (ordered.len() - 1) as f64 * (pct / 100.0);
    let lower = rank.floor() as usize;
    let upper = (lower + 1).min(ordered.len() - 1);
    let fraction = rank - lower as f64;
    if fraction == 0.0 {
        ordered[lower]
    } else {
        ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    }
}

/// Summarise latency samples, or `None` when there is nothing to summarise.
pub fn compute_latency_stats(values: &[f64]) -> Option<LatencyStats> {
    if values.is_empty() {
        return None;
    }
    let mut ordered: Vec<f64> = values.to_vec();
    // `total_cmp` is a total order over f64 and agrees with `<` for every non-NaN value,
    // so it cannot panic on an unexpected sample the way `partial_cmp().unwrap()` would.
    ordered.sort_by(f64::total_cmp);
    let count = ordered.len() as u64;
    let sum: f64 = ordered.iter().sum();
    Some(LatencyStats {
        count,
        mean: sum / ordered.len() as f64,
        p50: percentile(&ordered, 50.0),
        p95: percentile(&ordered, 95.0),
        p99: percentile(&ordered, 99.0),
        min: ordered[0],
        max: ordered[ordered.len() - 1],
    })
}

/// Aggregate per-request records into a `BenchmarkReport`.
///
/// `rps` is goodput (`completed_requests / duration_s`) so failed requests never inflate
/// throughput; `output_tokens_per_sec` counts only tokens of successful requests.
pub fn aggregate_report(
    scenario_name: &str,
    target_url: &str,
    records: &[RequestRecord],
    duration_s: f64,
) -> BenchmarkReport {
    let total_requests = records.len() as u64;
    let mut completed_requests: u64 = 0;
    let mut errors: BTreeMap<String, u64> = BTreeMap::new();

    let mut ttft_values: Vec<f64> = Vec::with_capacity(records.len());
    let mut itl_values: Vec<f64> = Vec::new();
    let mut e2e_values: Vec<f64> = Vec::with_capacity(records.len());
    let mut output_tokens: u64 = 0;

    for record in records {
        if !record.ok {
            let key = record.error_type.as_deref().unwrap_or(UNKNOWN_ERROR_TYPE);
            *errors.entry(key.to_owned()).or_insert(0) += 1;
            continue;
        }
        completed_requests += 1;
        output_tokens += record.output_tokens;
        if let Some(ttft) = record.ttft_ms {
            ttft_values.push(ttft);
        }
        if let Some(e2e) = record.e2e_ms {
            e2e_values.push(e2e);
        }
        itl_values.extend_from_slice(&record.itl_ms);
    }

    let failed_requests = total_requests - completed_requests;
    // A zero (or negative) wall-clock duration cannot produce a meaningful rate; report 0
    // instead of inventing an infinite throughput.
    let duration = duration_s.max(0.0);
    let (rps, output_tokens_per_sec) = if duration > 0.0 {
        (
            completed_requests as f64 / duration,
            output_tokens as f64 / duration,
        )
    } else {
        (0.0, 0.0)
    };

    BenchmarkReport {
        scenario: scenario_name.to_owned(),
        target_url: target_url.to_owned(),
        total_requests,
        completed_requests,
        failed_requests,
        error_rate: if total_requests == 0 {
            0.0
        } else {
            failed_requests as f64 / total_requests as f64
        },
        duration_s: duration,
        rps,
        output_tokens_per_sec,
        ttft_ms: compute_latency_stats(&ttft_values),
        itl_ms: compute_latency_stats(&itl_values),
        e2e_ms: compute_latency_stats(&e2e_values),
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn percentile_is_linear_interpolated() {
        let ordered = [1.0, 2.0, 3.0, 4.0];
        approx(percentile(&ordered, 0.0), 1.0);
        approx(percentile(&ordered, 50.0), 2.5); // mean of the middle pair
        approx(percentile(&ordered, 95.0), 3.85);
        approx(percentile(&ordered, 99.0), 3.97);
        approx(percentile(&ordered, 100.0), 4.0);
        approx(percentile(&[7.5], 99.0), 7.5);
        approx(percentile(&[1.0, 10.0], 50.0), 5.5);
    }

    #[test]
    fn latency_stats_match_the_python_contract() {
        let stats = compute_latency_stats(&[4.0, 1.0, 3.0, 2.0]).unwrap();
        assert_eq!(stats.count, 4);
        approx(stats.mean, 2.5);
        approx(stats.p50, 2.5);
        approx(stats.p95, 3.85);
        approx(stats.p99, 3.97);
        approx(stats.min, 1.0);
        approx(stats.max, 4.0);
        assert!(compute_latency_stats(&[]).is_none());
    }

    #[test]
    fn failed_records_never_pollute_latency_or_tokens() {
        let records = vec![
            RequestRecord::success(Some(10.0), vec![2.0, 3.0], 30.0, 3, Some(200)),
            RequestRecord::success(Some(20.0), vec![1.0], 40.0, 2, Some(200)),
            RequestRecord::failure("incomplete_stream", Some(200)),
            RequestRecord {
                // A partially measured failure: every latency field must be discarded.
                ok: false,
                ttft_ms: Some(999.0),
                itl_ms: vec![888.0],
                e2e_ms: Some(777.0),
                output_tokens: 500,
                error_type: Some("invalid_json".to_owned()),
                status_code: Some(200),
            },
            RequestRecord::failure("timeout", None),
        ];

        let report = aggregate_report("scenario", "http://target", &records, 2.0);

        assert_eq!(report.total_requests, 5);
        assert_eq!(report.completed_requests, 2);
        assert_eq!(report.failed_requests, 3);
        approx(report.error_rate, 0.6);
        approx(report.duration_s, 2.0);
        // goodput: 2 completed / 2s, NOT 5/2s
        approx(report.rps, 1.0);
        assert_eq!(report.ttft_ms.as_ref().unwrap().count, 2);
        assert_eq!(report.ttft_ms.as_ref().unwrap().max, 20.0);
        assert_eq!(report.e2e_ms.as_ref().unwrap().count, 2);
        assert_eq!(report.e2e_ms.as_ref().unwrap().max, 40.0);
        assert_eq!(report.itl_ms.as_ref().unwrap().count, 3);
        assert_eq!(report.itl_ms.as_ref().unwrap().max, 3.0);
        // tokens: 3 + 2, never the 500 from the failed record
        approx(report.output_tokens_per_sec, 2.5);
        assert_eq!(
            report.errors,
            BTreeMap::from([
                ("incomplete_stream".to_owned(), 1u64),
                ("invalid_json".to_owned(), 1u64),
                ("timeout".to_owned(), 1u64),
            ])
        );
    }

    #[test]
    fn all_failed_report_has_zero_goodput_and_no_stats() {
        let records = vec![
            RequestRecord::failure("http_503", Some(503)),
            RequestRecord::failure("http_503", Some(503)),
        ];
        let report = aggregate_report("scenario", "http://target", &records, 1.0);
        assert_eq!(report.completed_requests, 0);
        assert_eq!(report.failed_requests, 2);
        approx(report.error_rate, 1.0);
        approx(report.rps, 0.0);
        approx(report.output_tokens_per_sec, 0.0);
        assert!(report.ttft_ms.is_none());
        assert!(report.itl_ms.is_none());
        assert!(report.e2e_ms.is_none());
        assert_eq!(
            report.errors,
            BTreeMap::from([("http_503".to_owned(), 2u64)])
        );
    }

    #[test]
    fn zero_duration_does_not_divide_by_zero() {
        let records = vec![RequestRecord::success(Some(1.0), vec![], 1.0, 1, Some(200))];
        let report = aggregate_report("s", "http://t", &records, 0.0);
        approx(report.rps, 0.0);
        approx(report.output_tokens_per_sec, 0.0);
        approx(report.duration_s, 0.0);
    }

    #[test]
    fn unknown_failure_bucket_is_recorded_not_dropped() {
        let record = RequestRecord {
            ok: false,
            ttft_ms: None,
            itl_ms: Vec::new(),
            e2e_ms: None,
            output_tokens: 0,
            error_type: None,
            status_code: None,
        };
        let report = aggregate_report("s", "http://t", &[record], 1.0);
        assert_eq!(report.failed_requests, 1);
        assert_eq!(
            report.errors,
            BTreeMap::from([(UNKNOWN_ERROR_TYPE.to_owned(), 1u64)])
        );
    }
}
