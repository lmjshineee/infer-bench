// curl_multi based asynchronous load runner (SPEC §5 measurement contract).
//
// V1E: requests are sharded across worker threads, one independent `curl_multi` event
// loop per worker (see shard.hpp). The per-worker in-flight quotas sum to
// `max_concurrency`, so the global concurrency bound is preserved without a shared lock.
//
// * `started` is read immediately before the easy handle is handed to curl_multi, and a
//   handle is only added while its worker has a free slot, so queueing behind the
//   concurrency limit is excluded from every latency sample.
// * TTFT is the first frame with a non-empty `choices[0].delta.content`.
// * ITL is the gap between two consecutive tokens of the same request.
// * E2E is the moment the `data: [DONE]` frame arrives.
// * Only a stream that reached `[DONE]` is `ok = true`. Non-2xx, timeouts, truncated
//   streams and malformed frames are counted failures with an `error_type` and never
//   contribute latency samples.

#pragma once

#include <optional>
#include <string>

#include "metrics.hpp"
#include "scenario.hpp"
#include "url.hpp"

namespace infer_bench {

struct RunnerError {
  std::string message;
};

// Load-test `target_url` according to `scenario` and aggregate a report.
std::optional<BenchmarkReport> run_benchmark(const ScenarioConfig& scenario,
                                             const std::string& target_url,
                                             const std::string& api_key, RunnerError* error);

}  // namespace infer_bench
