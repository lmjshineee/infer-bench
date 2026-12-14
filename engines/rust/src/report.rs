//! JSON report shape, byte-for-byte compatible with `BenchmarkReport` in
//! `src/infer_bench/schemas.py`.
//!
//! Field names, order, nullability and numeric types are part of the shared contract:
//! `BenchmarkReport.from_dict(...)` must be able to consume this JSON unmodified.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Mirrors `LatencyStats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    pub count: u64,
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub min: f64,
    pub max: f64,
}

/// Mirrors `BenchmarkReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub scenario: String,
    pub target_url: String,
    pub total_requests: u64,
    pub completed_requests: u64,
    pub failed_requests: u64,
    pub error_rate: f64,
    pub duration_s: f64,
    pub rps: f64,
    pub output_tokens_per_sec: f64,
    pub ttft_ms: Option<LatencyStats>,
    pub itl_ms: Option<LatencyStats>,
    pub e2e_ms: Option<LatencyStats>,
    /// `error_type -> count`, sorted like the Python implementation's `dict(sorted(...))`.
    pub errors: BTreeMap<String, u64>,
}

impl BenchmarkReport {
    /// Serialize with the same pretty layout and trailing newline as the Python CLI.
    pub fn to_json_pretty(&self) -> String {
        let mut json =
            serde_json::to_string_pretty(self).expect("BenchmarkReport is always serializable");
        json.push('\n');
        json
    }
}
