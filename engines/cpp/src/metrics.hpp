// Per-request records, latency percentiles and report aggregation (SPEC §5).
//
// Error-isolation hard rule: only `ok == true` records contribute to `ttft_ms`, `itl_ms`,
// `e2e_ms` and `output_tokens`. Failed records contribute exclusively to
// `failed_requests`, `error_rate` and `errors[error_type]`, so a partially streamed
// failure can never pollute a latency percentile.

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace infer_bench {

// Unknown failure bucket: a failed record must never be silently dropped.
inline constexpr const char* kUnknownErrorType = "unknown";

// Mirrors `RequestRecord` in `src/infer_bench/schemas.py`.
struct RequestRecord {
  bool ok = false;
  std::optional<double> ttft_ms;
  std::vector<double> itl_ms;
  std::optional<double> e2e_ms;
  std::int64_t output_tokens = 0;
  std::string error_type;
  std::optional<long> status_code;
};

// Mirrors `LatencyStats`.
struct LatencyStats {
  std::int64_t count = 0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double min = 0.0;
  double max = 0.0;
};

// Mirrors `BenchmarkReport`.
struct BenchmarkReport {
  std::string scenario;
  std::string target_url;
  std::int64_t total_requests = 0;
  std::int64_t completed_requests = 0;
  std::int64_t failed_requests = 0;
  double error_rate = 0.0;
  double duration_s = 0.0;
  double rps = 0.0;
  double output_tokens_per_sec = 0.0;
  std::optional<LatencyStats> ttft_ms;
  std::optional<LatencyStats> itl_ms;
  std::optional<LatencyStats> e2e_ms;
  std::map<std::string, std::int64_t> errors;  // sorted, like `dict(sorted(...))`
};

// Linear-interpolation percentile over an ascending-sorted sample (the numpy/"inclusive"
// convention): `rank = (n - 1) * pct / 100`, interpolated between the two nearest order
// statistics, so p0/p100 are exactly min/max.
double percentile(const std::vector<double>& ordered, double pct);

// Summarise latency samples, or `std::nullopt` when there is nothing to summarise.
std::optional<LatencyStats> compute_latency_stats(const std::vector<double>& values);

// Aggregate per-request records into a report. `rps` is goodput
// (`completed_requests / duration_s`), never raw dispatch rate.
BenchmarkReport aggregate_report(const std::string& scenario_name, const std::string& target_url,
                                 const std::vector<RequestRecord>& records, double duration_s);

}  // namespace infer_bench
