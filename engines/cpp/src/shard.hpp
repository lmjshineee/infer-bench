// Deterministic fan-out plan for the multithreaded runner (V1E).
//
// The engine keeps the SPEC §5 concurrency contract by construction: `max_concurrency`
// is partitioned into per-worker quotas that sum to exactly the global limit, so the
// number of transfers in flight across all curl_multi loops can never exceed the
// scenario's `max_concurrency`. Request `i` is owned by worker `i % workers`, which
// interleaves the (deterministic) prompt set evenly without any shared queue or lock.
//
// This file is curl-free so the plan can be unit-tested under ASan/UBSan.

#pragma once

#include <cstddef>
#include <vector>

namespace infer_bench {

struct ShardPlan {
  // Number of worker threads, always within [1, min(max_concurrency, total_requests)].
  std::size_t workers = 1;
  // Per-worker in-flight quota; `quotas.size() == workers` and the sum is exactly
  // `max_concurrency` (differing by at most one between workers).
  std::vector<long long> quotas;
};

// Build the fan-out plan. `requested_workers <= 0` means "pick automatically"; the value
// is clamped so a plan is always usable. `total_requests == 0` or `max_concurrency <= 0`
// yields `workers == 0` with empty quotas (the caller rejects those scenarios first).
ShardPlan plan_shards(std::size_t total_requests, long long max_concurrency,
                      long long requested_workers);

// Global request index owned by `worker` at its `local_index`-th dispatch (round-robin).
inline std::size_t shard_index(std::size_t worker, std::size_t local_index,
                               std::size_t workers) {
  return worker + local_index * workers;
}

}  // namespace infer_bench
