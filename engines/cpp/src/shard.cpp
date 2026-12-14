#include "shard.hpp"

#include <algorithm>

namespace infer_bench {

ShardPlan plan_shards(std::size_t total_requests, long long max_concurrency,
                      long long requested_workers) {
  ShardPlan plan;
  if (total_requests == 0 || max_concurrency <= 0) {
    plan.workers = 0;
    return plan;
  }

  const long long total = static_cast<long long>(total_requests);
  const long long ceiling = std::min(max_concurrency, total);
  long long workers = requested_workers > 0 ? requested_workers : ceiling;
  workers = std::clamp(workers, 1LL, ceiling);
  plan.workers = static_cast<std::size_t>(workers);

  // Every worker gets at least floor(max_concurrency / workers) slots; the remainder is
  // handed out one at a time so the quotas differ by at most one and sum exactly.
  plan.quotas.assign(static_cast<std::size_t>(workers), max_concurrency / workers);
  const long long remainder = max_concurrency % workers;
  for (long long index = 0; index < remainder; ++index) {
    plan.quotas[static_cast<std::size_t>(index)] += 1;
  }
  return plan;
}

}  // namespace infer_bench
