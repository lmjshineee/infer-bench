// curl_multi based asynchronous load runner (SPEC §5 measurement contract).
//
// V1E shards the work across `plan_shards(...)` worker threads. Every worker owns an
// independent `curl_multi` event loop, its own easy handles and its own HTTP/1.1
// keep-alive connection pool, so the hot path has no shared mutable state and no locks.
// The per-worker in-flight quotas sum to `max_concurrency`, so the *global* concurrency
// contract holds by construction; worker `t` owns request indices `t, t+N, t+2N, ...`
// (round-robin) which keeps each worker's share of the deterministic prompt set balanced.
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

#include "runner.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "json.hpp"
#include "report.hpp"
#include "shard.hpp"
#include "sse.hpp"

namespace infer_bench {
namespace {

using Clock = std::chrono::steady_clock;

constexpr long kMaxWaitMs = 1000;
constexpr long kConnectTimeoutCeilingMs = 30000;
// Let large unpaced batches start connecting while the rest is still being dispatched.
// Kept small so several workers starting together cannot burst more simultaneous SYNs at
// a local target than a typical server's accept backlog can take.
constexpr std::size_t kPerformEvery = 8;

double elapsed_ms(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

// One in-flight transfer. Addresses are stable because a worker keeps its transfers in a
// preallocated vector for the whole run, and the address is handed to curl via
// CURLOPT_PRIVATE.
struct Transfer {
  std::size_t index = 0;
  Clock::time_point started_at;
  sse::Decoder decoder;
  bool saw_body = false;
  bool first_token_seen = false;
  bool done_seen = false;
  Clock::time_point first_token_at;
  Clock::time_point last_token_at;
  Clock::time_point done_at;
  std::int64_t output_tokens = 0;
  bool has_usage_tokens = false;
  std::int64_t usage_completion_tokens = 0;
  std::vector<double> itl_ms;

  // A malformed frame aborts the transfer; the reason must survive until completion.
  enum class LocalError { None, InvalidJson, InvalidPayload };
  LocalError error = LocalError::None;
};

// Consume one network chunk. Returning a short count aborts the transfer (used to stop
// parsing after a malformed frame); a `[DONE]` frame only records the end-to-end
// timestamp, the remaining bytes are drained so curl can keep the connection alive.
std::size_t write_callback(char* data, std::size_t size, std::size_t count, void* userdata) {
  auto* transfer = static_cast<Transfer*>(userdata);
  const std::size_t total = size * count;
  if (total == 0 || transfer->done_seen) {
    return total;
  }
  transfer->saw_body = true;

  // `feed_each` hands out zero-copy views; staying inside the callback avoids allocating
  // a string per SSE frame on the hot path.
  bool aborted = false;
  transfer->decoder.feed_each(std::string_view(data, total), [&](std::string_view payload) {
    if (aborted || transfer->done_seen) {
      return;
    }
    if (payload == sse::kDoneSentinel) {
      transfer->done_seen = true;
      transfer->done_at = Clock::now();
      return;
    }
    json::ParseError parse_error;
    const auto event = json::parse(payload, &parse_error);
    if (!event.has_value()) {
      transfer->error = Transfer::LocalError::InvalidJson;
      aborted = true;
      return;
    }
    const sse::Content content = sse::extract_content(*event);
    if (content.status == sse::ContentStatus::ShapeError) {
      transfer->error = Transfer::LocalError::InvalidPayload;
      aborted = true;
      return;
    }
    const sse::Usage usage = sse::extract_usage(*event);
    if (usage.status == sse::UsageStatus::Invalid) {
      transfer->error = Transfer::LocalError::InvalidPayload;
      aborted = true;
      return;
    }
    if (usage.status == sse::UsageStatus::ValidTokens) {
      transfer->has_usage_tokens = true;
      transfer->usage_completion_tokens = usage.completion_tokens;
    }
    if (!content.has_token()) {
      return;
    }
    const Clock::time_point token_at = Clock::now();
    if (!transfer->first_token_seen) {
      transfer->first_token_seen = true;
      transfer->first_token_at = token_at;
    } else {
      transfer->itl_ms.push_back(elapsed_ms(transfer->last_token_at, token_at));
    }
    transfer->last_token_at = token_at;
    ++transfer->output_tokens;
  });
  // A short count aborts the transfer (used to stop after a malformed frame); a `[DONE]`
  // frame only records the end-to-end timestamp and lets the remaining bytes drain so
  // curl can keep the connection alive.
  return aborted ? 0 : total;
}

// Map one finished transfer onto a RequestRecord, classifying every failure explicitly.
// SPEC §5: only a stream that reached `[DONE]` may contribute latency samples.
void finish_transfer(const Transfer& transfer, CURLcode result, long status,
                     RequestRecord& record) {
  record.status_code = status > 0 ? std::optional<long>(status) : std::nullopt;
  record.ok = false;
  record.ttft_ms = std::nullopt;
  record.itl_ms.clear();
  record.e2e_ms = std::nullopt;
  record.output_tokens = 0;
  record.error_type.clear();

  // SPEC §8.4: non-2xx always wins, even when the body carried `data: [DONE]` or
  // malformed frames; any latency samples observed for it are discarded.
  if (status > 0 && !(status >= 200 && status < 300)) {
    record.error_type = "http_" + std::to_string(status);
    return;
  }

  if (transfer.done_seen) {
    record.ok = true;
    if (transfer.first_token_seen) {
      record.ttft_ms = elapsed_ms(transfer.started_at, transfer.first_token_at);
    }
    record.itl_ms = transfer.itl_ms;
    record.e2e_ms = elapsed_ms(transfer.started_at, transfer.done_at);
    record.output_tokens =
        transfer.has_usage_tokens ? transfer.usage_completion_tokens : transfer.output_tokens;
    return;
  }

  switch (transfer.error) {
    case Transfer::LocalError::InvalidJson:
      record.error_type = "invalid_json";
      return;
    case Transfer::LocalError::InvalidPayload:
      record.error_type = "invalid_payload";
      return;
    case Transfer::LocalError::None:
      break;
  }
  if (result == CURLE_OPERATION_TIMEDOUT) {
    record.error_type = "timeout";
    return;
  }
  // A transport failure after the first body byte means the stream broke mid-flight;
  // before that it is a plain connection error. Both are recorded, never swallowed.
  record.error_type = transfer.saw_body ? "incomplete_stream" : "client_error";
}

std::string build_request_body(const ScenarioConfig& scenario, const std::string& prompt) {
  std::string body;
  body.reserve(prompt.size() + 128);
  body += "{\"model\":";
  body += format_json_string(scenario.model);
  body += ",\"messages\":[{\"role\":\"user\",\"content\":";
  body += format_json_string(prompt);
  body += "}],\"stream\":true,\"max_tokens\":";
  body += std::to_string(scenario.max_tokens);
  if (scenario.include_usage) {
    body += ",\"stream_options\":{\"include_usage\":true}";
  }
  body += "}";
  return body;
}

struct CurlGlobal {
  CurlGlobal() : ok(curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK) {}
  ~CurlGlobal() {
    if (ok) {
      curl_global_cleanup();
    }
  }
  CurlGlobal(const CurlGlobal&) = delete;
  CurlGlobal& operator=(const CurlGlobal&) = delete;

  bool ok;
};

struct RequestOptions {
  std::string url;
  std::string api_key;
  long timeout_ms = 15000;
  std::map<std::string, std::string> extra_headers;
};

bool to_lower_equal(std::string_view left, std::string_view right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t i = 0; i < left.size(); ++i) {
    char l = left[i];
    char r = right[i];
    if (l >= 'A' && l <= 'Z') {
      l = static_cast<char>(l - 'A' + 'a');
    }
    if (r >= 'A' && r <= 'Z') {
      r = static_cast<char>(r - 'A' + 'a');
    }
    if (l != r) {
      return false;
    }
  }
  return true;
}

bool validate_extra_headers(const std::map<std::string, std::string>& headers,
                            std::string& error) {
  for (const auto& [name, value] : headers) {
    if (name.find_first_not_of(" \t") == std::string::npos) {
      error = "scenario field 'extra_headers' header name must be a non-empty string";
      return false;
    }
    if (name.find('\r') != std::string::npos || name.find('\n') != std::string::npos ||
        value.find('\r') != std::string::npos || value.find('\n') != std::string::npos) {
      error = "scenario field 'extra_headers' must not contain CR or LF characters";
      return false;
    }
  }
  return true;
}

void configure_handle(CURL* handle, const RequestOptions& options, const std::string& body,
                      curl_slist* headers, Transfer& transfer) {
  curl_easy_setopt(handle, CURLOPT_URL, options.url.c_str());
  curl_easy_setopt(handle, CURLOPT_POST, 1L);
  curl_easy_setopt(handle, CURLOPT_POSTFIELDS, body.data());
  curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
  curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, &write_callback);
  curl_easy_setopt(handle, CURLOPT_WRITEDATA, &transfer);
  curl_easy_setopt(handle, CURLOPT_PRIVATE, &transfer);
  curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(handle, CURLOPT_TIMEOUT_MS, options.timeout_ms);
  curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT_MS,
                   std::min(options.timeout_ms, kConnectTimeoutCeilingMs));
  // A benchmark must measure the target directly. The Python (aiohttp trust_env=False) and
  // Rust engines ignore `http_proxy`/`https_proxy`, so libcurl must too -- otherwise an
  // ambient proxy in the operator's shell silently inserts a hop (and its own 502s) into
  // every latency sample.
  curl_easy_setopt(handle, CURLOPT_PROXY, "");
}

// Outcome of one worker thread. Written by exactly one thread and read only after join.
struct WorkerResult {
  bool failed = false;
  std::string failure;
};

// Worker count. A local benchmark target shares the machine with the generator, so using
// every logical CPU (including efficiency cores) oversubscribes it and hurts throughput;
// half the logical CPUs (rounded up) leaves headroom for the server while still spreading
// the event loops, SSE decoding and JSON parsing across the performance cores.
// `INFER_BENCH_CPP_THREADS` pins the count for reproducible benchmarking (a tuning knob
// only: the CLI and report contract are unchanged).
long long resolve_requested_workers() {
  long long requested = static_cast<long long>(std::thread::hardware_concurrency());
  if (requested <= 0) {
    requested = 1;
  }
  requested = (requested + 1) / 2;
  if (const char* raw = std::getenv("INFER_BENCH_CPP_THREADS")) {
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(raw, &end, 10);
    if (errno == 0 && end != raw && *end == '\0' && parsed > 0) {
      requested = parsed;
    }
  }
  return requested;
}

// Run one shard: an independent curl_multi loop that dispatches only the request indices
// owned by `worker_index` and writes their records into the shared, index-addressed
// `records` vector (distinct elements per worker, so no synchronisation is required).
void run_worker(std::size_t worker_index, long long quota, const ScenarioConfig& scenario,
                const RequestOptions& options, const std::vector<std::string>& bodies,
                std::vector<RequestRecord>& records, std::size_t workers, std::size_t total,
                Clock::time_point start, WorkerResult& result) {
  if (worker_index >= total) {
    return;
  }
  const std::size_t local_count = (total - worker_index + workers - 1) / workers;

  CURLM* multi = curl_multi_init();
  if (multi == nullptr) {
    result.failed = true;
    result.failure = "cannot create curl multi handle";
    return;
  }
  curl_multi_setopt(multi, CURLMOPT_MAX_TOTAL_CONNECTIONS, quota);
  curl_multi_setopt(multi, CURLMOPT_MAXCONNECTS, quota);

  curl_slist* headers = nullptr;
  const auto append_header = [&headers](const std::string& line) {
    curl_slist* updated = curl_slist_append(headers, line.c_str());
    if (updated == nullptr) {
      return false;
    }
    headers = updated;
    return true;
  };
  bool headers_ok = append_header("Content-Type: application/json") &&
                    append_header("Accept: text/event-stream");
  if (headers_ok) {
    for (const auto& [name, value] : options.extra_headers) {
      if (!options.api_key.empty() && to_lower_equal(name, "authorization")) {
        continue;
      }
      if (!append_header(name + ": " + value)) {
        headers_ok = false;
        break;
      }
    }
  }
  if (headers_ok && !options.api_key.empty()) {
    headers_ok = append_header("Authorization: Bearer " + options.api_key);
  }
  if (!headers_ok) {
    curl_slist_free_all(headers);
    curl_multi_cleanup(multi);
    result.failed = true;
    result.failure = "cannot build curl headers";
    return;
  }

  // Stable addresses for CURLOPT_PRIVATE: sized once, never reallocated.
  std::vector<Transfer> transfers(local_count);
  std::vector<CURL*> handles(local_count, nullptr);
  // Easy handles are expensive to create; each worker recycles at most `quota` of them
  // (one per in-flight slot) via curl_easy_reset, which keeps the multi handle's
  // connection cache and therefore the HTTP/1.1 keep-alive sockets intact.
  std::vector<CURL*> idle_handles;
  idle_handles.reserve(static_cast<std::size_t>(quota));

  const auto cleanup = [&]() {
    for (CURL* handle : handles) {
      if (handle != nullptr) {
        curl_multi_remove_handle(multi, handle);
        curl_easy_cleanup(handle);
      }
    }
    for (CURL* handle : idle_handles) {
      curl_easy_cleanup(handle);
    }
    curl_multi_cleanup(multi);
    curl_slist_free_all(headers);
  };

  std::size_t next_local = 0;
  long long active = 0;
  std::size_t dispatched_since_perform = 0;

  // Is the globally scheduled depart time of `global_index` already reached? Unpaced runs
  // are always due. Reading `Clock::now()` per dispatch keeps the open-loop schedule
  // anchored to the shared run start, never to this worker's own progress.
  const auto is_due = [&](std::size_t global_index) {
    if (!scenario.arrival_rate_rps.has_value()) {
      return true;
    }
    const auto offset = std::chrono::duration<double>(
        static_cast<double>(global_index) / *scenario.arrival_rate_rps);
    return Clock::now() >= start + std::chrono::duration_cast<Clock::duration>(offset);
  };

  while (!result.failed) {
    // Dispatch: only while this worker has a free slot, and (when paced) only once the
    // request's globally scheduled depart time has passed. `started_at` is read here, so
    // queueing behind the concurrency limit never leaks into TTFT.
    while (next_local < local_count && active < quota) {
      const std::size_t global_index = shard_index(worker_index, next_local, workers);
      if (!is_due(global_index)) {
        break;
      }
      CURL* handle = nullptr;
      if (!idle_handles.empty()) {
        handle = idle_handles.back();
        idle_handles.pop_back();
        curl_easy_reset(handle);
      } else {
        handle = curl_easy_init();
      }
      if (handle == nullptr) {
        result.failed = true;
        result.failure = "curl_easy_init failed";
        break;
      }
      Transfer& transfer = transfers[next_local];
      transfer.index = global_index;
      transfer.started_at = Clock::now();
      configure_handle(handle, options, bodies[global_index], headers, transfer);
      if (curl_multi_add_handle(multi, handle) != CURLM_OK) {
        curl_easy_cleanup(handle);
        result.failed = true;
        result.failure = "curl_multi_add_handle failed";
        break;
      }
      handles[next_local] = handle;
      ++next_local;
      ++active;
      if (++dispatched_since_perform >= kPerformEvery) {
        dispatched_since_perform = 0;
        int in_flight = 0;
        curl_multi_perform(multi, &in_flight);
      }
    }
    if (result.failed) {
      break;
    }
    if (next_local >= local_count && active == 0) {
      break;
    }

    int running = 0;
    curl_multi_perform(multi, &running);

    // Reap every completion, mapping it to its RequestRecord.
    int queued = 0;
    while (CURLMsg* message = curl_multi_info_read(multi, &queued)) {
      if (message->msg != CURLMSG_DONE) {
        continue;
      }
      CURL* handle = message->easy_handle;
      void* private_ptr = nullptr;
      curl_easy_getinfo(handle, CURLINFO_PRIVATE, &private_ptr);
      auto* transfer = static_cast<Transfer*>(private_ptr);
      long status = 0;
      curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status);
      finish_transfer(*transfer, message->data.result, status, records[transfer->index]);
      curl_multi_remove_handle(multi, handle);
      handles[(transfer->index - worker_index) / workers] = nullptr;
      idle_handles.push_back(handle);
      --active;
    }
    if (next_local >= local_count && active == 0) {
      break;
    }

    // A freed slot with a due request must be dispatched now, not after an event-loop
    // sleep: when a whole wave completes at once the multi handle has no live sockets and
    // curl_multi_poll would block for the full kMaxWaitMs before the next wave starts.
    if (next_local < local_count && active < quota &&
        is_due(shard_index(worker_index, next_local, workers))) {
      continue;
    }

    long wait_ms = kMaxWaitMs;
    if (next_local < local_count && scenario.arrival_rate_rps.has_value() && active < quota) {
      const std::size_t global_index = shard_index(worker_index, next_local, workers);
      const double due_s = static_cast<double>(global_index) / *scenario.arrival_rate_rps -
                           std::chrono::duration<double>(Clock::now() - start).count();
      wait_ms = due_s <= 0.0 ? 0 : static_cast<long>(std::ceil(due_s * 1000.0));
    }
    long suggested_ms = kMaxWaitMs;
    if (curl_multi_timeout(multi, &suggested_ms) == CURLM_OK && suggested_ms >= 0) {
      wait_ms = std::min(wait_ms, suggested_ms);
    }
    wait_ms = std::clamp(wait_ms, 0L, kMaxWaitMs);
    int ready = 0;
    curl_multi_poll(multi, nullptr, 0, static_cast<int>(wait_ms), &ready);
  }

  cleanup();
}

// Run one batch (warmup or measured) across the sharded workers. Returns the elapsed
// seconds from just before thread launch until all workers join, or nullopt on failure.
std::optional<double> execute_batch(const ScenarioConfig& scenario,
                                    const RequestOptions& options,
                                    const std::vector<std::string>& bodies,
                                    std::size_t total, long long max_concurrency,
                                    std::vector<RequestRecord>& records,
                                    std::string& failure) {
  const ShardPlan plan = plan_shards(total, max_concurrency, resolve_requested_workers());
  std::vector<WorkerResult> results(plan.workers);
  std::vector<std::thread> threads;
  threads.reserve(plan.workers);

  const auto start = Clock::now();
  try {
    for (std::size_t index = 0; index < plan.workers; ++index) {
      const long long quota = plan.quotas[index];
      threads.emplace_back([&, index, quota]() {
        run_worker(index, quota, scenario, options, bodies, records, plan.workers, total, start,
                   results[index]);
      });
    }
  } catch (const std::system_error& exception) {
    for (std::thread& thread : threads) {
      thread.join();
    }
    failure = std::string("cannot start worker thread: ") + exception.what();
    return std::nullopt;
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  const double duration_s = std::chrono::duration<double>(Clock::now() - start).count();

  for (std::size_t index = 0; index < results.size(); ++index) {
    if (!results[index].failed) {
      continue;
    }
    failure = plan.workers > 1 ? "worker " + std::to_string(index) + ": " + results[index].failure
                               : results[index].failure;
    return std::nullopt;
  }
  return duration_s;
}

}  // namespace

std::optional<BenchmarkReport> run_benchmark(const ScenarioConfig& scenario,
                                             const std::string& target_url,
                                             const std::string& api_key, RunnerError* error) {
  RunnerError local;
  RunnerError& sink = error != nullptr ? *error : local;

  if (scenario.num_requests <= 0) {
    sink.message = "num_requests must be > 0, got " + std::to_string(scenario.num_requests);
    return std::nullopt;
  }
  if (scenario.max_concurrency <= 0) {
    sink.message =
        "max_concurrency must be > 0, got " + std::to_string(scenario.max_concurrency);
    return std::nullopt;
  }
  if (scenario.arrival_rate_rps.has_value() && !(*scenario.arrival_rate_rps > 0.0)) {
    sink.message = "arrival_rate_rps must be > 0 when set, got " +
                   std::to_string(*scenario.arrival_rate_rps);
    return std::nullopt;
  }
  if (scenario.warmup_requests < 0) {
    sink.message =
        "warmup_requests must be >= 0, got " + std::to_string(scenario.warmup_requests);
    return std::nullopt;
  }
  if (!validate_extra_headers(scenario.extra_headers, sink.message)) {
    return std::nullopt;
  }

  const std::size_t total = static_cast<std::size_t>(scenario.num_requests);
  const long long max_concurrency = static_cast<long long>(scenario.max_concurrency);
  const std::vector<std::string> prompts = generate_prompts(scenario);
  std::vector<std::string> bodies;
  bodies.reserve(total);
  for (const std::string& prompt : prompts) {
    bodies.push_back(build_request_body(scenario, prompt));
  }

  RequestOptions options;
  options.url = chat_completions_url(target_url);
  options.api_key = api_key;
  options.timeout_ms =
      static_cast<long>(std::clamp(std::ceil(scenario.timeout_s * 1000.0), 1.0,
                                   24.0 * 3600.0 * 1000.0));
  options.extra_headers = scenario.extra_headers;

  // curl_global_init() is not thread-safe, so it must happen before any worker starts.
  CurlGlobal curl_global;
  if (!curl_global.ok) {
    sink.message = "cannot initialise libcurl";
    return std::nullopt;
  }

  if (scenario.warmup_requests > 0) {
    const std::size_t warmup_total = static_cast<std::size_t>(scenario.warmup_requests);
    std::vector<std::string> warmup_bodies;
    warmup_bodies.reserve(warmup_total);
    for (const std::string& prompt : generate_warmup_prompts(scenario)) {
      warmup_bodies.push_back(build_request_body(scenario, prompt));
    }
    // Warmup is unpaced, bounded by max_concurrency, and its records and timing are
    // discarded before the measured window begins.
    ScenarioConfig warmup_scenario = scenario;
    warmup_scenario.arrival_rate_rps.reset();
    std::vector<RequestRecord> warmup_records(warmup_total);
    std::string failure;
    if (!execute_batch(warmup_scenario, options, warmup_bodies, warmup_total, max_concurrency,
                       warmup_records, failure)
             .has_value()) {
      sink.message = failure;
      return std::nullopt;
    }
  }

  std::vector<RequestRecord> records(total);
  std::string failure;
  const auto duration_s = execute_batch(scenario, options, bodies, total, max_concurrency,
                                        records, failure);
  if (!duration_s.has_value()) {
    sink.message = failure;
    return std::nullopt;
  }

  return aggregate_report(scenario.name, target_url, records, *duration_s);
}

}  // namespace infer_bench
