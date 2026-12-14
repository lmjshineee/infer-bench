#include "metrics.hpp"

#include <algorithm>
#include <cmath>

namespace infer_bench {

double percentile(const std::vector<double>& ordered, double pct) {
  if (ordered.empty()) {
    return 0.0;
  }
  if (ordered.size() == 1) {
    return ordered[0];
  }
  const double rank = static_cast<double>(ordered.size() - 1) * (pct / 100.0);
  const std::size_t lower = static_cast<std::size_t>(rank);
  const std::size_t upper = std::min(lower + 1, ordered.size() - 1);
  const double fraction = rank - static_cast<double>(lower);
  if (fraction == 0.0) {
    return ordered[lower];
  }
  return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction;
}

std::optional<LatencyStats> compute_latency_stats(const std::vector<double>& values) {
  if (values.empty()) {
    return std::nullopt;
  }
  std::vector<double> ordered(values);
  std::sort(ordered.begin(), ordered.end());

  LatencyStats stats;
  stats.count = static_cast<std::int64_t>(ordered.size());
  double sum = 0.0;
  for (const double value : ordered) {
    sum += value;
  }
  stats.mean = sum / static_cast<double>(ordered.size());
  stats.p50 = percentile(ordered, 50.0);
  stats.p95 = percentile(ordered, 95.0);
  stats.p99 = percentile(ordered, 99.0);
  stats.min = ordered.front();
  stats.max = ordered.back();
  return stats;
}

BenchmarkReport aggregate_report(const std::string& scenario_name, const std::string& target_url,
                                 const std::vector<RequestRecord>& records, double duration_s) {
  std::vector<double> ttft_values;
  std::vector<double> itl_values;
  std::vector<double> e2e_values;
  std::int64_t output_tokens = 0;
  std::int64_t completed_requests = 0;
  std::map<std::string, std::int64_t> errors;

  for (const RequestRecord& record : records) {
    if (!record.ok) {
      ++errors[record.error_type.empty() ? std::string(kUnknownErrorType) : record.error_type];
      continue;
    }
    ++completed_requests;
    if (record.ttft_ms.has_value()) {
      ttft_values.push_back(*record.ttft_ms);
    }
    if (record.e2e_ms.has_value()) {
      e2e_values.push_back(*record.e2e_ms);
    }
    for (const double itl : record.itl_ms) {
      itl_values.push_back(itl);
    }
    output_tokens += record.output_tokens;
  }

  BenchmarkReport report;
  report.scenario = scenario_name;
  report.target_url = target_url;
  report.total_requests = static_cast<std::int64_t>(records.size());
  report.completed_requests = completed_requests;
  report.failed_requests = report.total_requests - completed_requests;
  report.error_rate = report.total_requests > 0
                          ? static_cast<double>(report.failed_requests) /
                                static_cast<double>(report.total_requests)
                          : 0.0;
  // A zero (or negative) wall-clock duration cannot produce a meaningful rate; report 0
  // instead of dividing by zero or inventing an infinite throughput.
  const double duration = std::max(duration_s, 0.0);
  report.duration_s = duration;
  report.rps = duration > 0.0 ? static_cast<double>(completed_requests) / duration : 0.0;
  report.output_tokens_per_sec =
      duration > 0.0 ? static_cast<double>(output_tokens) / duration : 0.0;
  report.ttft_ms = compute_latency_stats(ttft_values);
  report.itl_ms = compute_latency_stats(itl_values);
  report.e2e_ms = compute_latency_stats(e2e_values);
  report.errors = std::move(errors);
  return report;
}

}  // namespace infer_bench
