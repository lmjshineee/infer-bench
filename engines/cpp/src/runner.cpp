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
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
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
#include "url.hpp"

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

  try {
    // `feed_each` hands out zero-copy views; staying inside the callback avoids allocating
    // a string per SSE frame on the hot path.
    bool aborted = false;
    const bool ok =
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
    if (!ok) {
      transfer->error = Transfer::LocalError::InvalidPayload;
      return 0;
    }
    // A short count aborts the transfer (used to stop after a malformed frame); a `[DONE]`
    // frame only records the end-to-end timestamp and lets the remaining bytes drain so
    // curl can keep the connection alive.
    return aborted ? 0 : total;
  } catch (...) {
    transfer->error = Transfer::LocalError::InvalidPayload;
    return 0;
  }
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
  // HTTP 2xx with clean EOF (e.g., 0-byte body) and no `[DONE]` is a truncated SSE stream,
  // matching Python and Rust `incomplete_stream`.
  if (status >= 200 && status < 300 && result == CURLE_OK) {
    record.error_type = "incomplete_stream";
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
        name.find('\0') != std::string::npos || value.find('\r') != std::string::npos ||
        value.find('\n') != std::string::npos || value.find('\0') != std::string::npos) {
      error = "scenario field 'extra_headers' must not contain CR, LF, or NUL characters";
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
#if defined(LIBCURL_VERSION_NUM) && LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(handle, CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(handle, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
}

// Outcome of one worker thread. Written by exactly one thread and read only after join.
struct WorkerResult {
  bool failed = false;
  std::string failure;
  bool has_finished_at = false;
  Clock::time_point finished_at;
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

// Synchronisation point at the end of the warmup phase. Every worker arrives once; the
// last arrival records the single shared measured-phase start timestamp. This keeps the
// same worker threads, curl_multi handles and keep-alive connection pools alive from
// warmup into the measured window without busy-waiting.
struct StartGate {
  std::mutex mutex;
  std::condition_variable cv;
  std::size_t expected = 0;
  std::size_t finished = 0;
  bool ready = false;
  Clock::time_point start;

  Clock::time_point wait() {
    std::unique_lock<std::mutex> lock(mutex);
    ++finished;
    if (finished >= expected) {
      start = Clock::now();
      ready = true;
      cv.notify_all();
    } else {
      cv.wait(lock, [this]() { return ready; });
    }
    return start;
  }

  // Thread creation failed part-way: release the workers that did start so join cannot
  // deadlock. They will report the failure through `WorkerResult`.
  void abort_to(std::size_t launched) {
    std::lock_guard<std::mutex> lock(mutex);
    expected = launched;
    if (launched == 0 || finished >= expected) {
      if (!ready) {
        start = Clock::now();
        ready = true;
      }
      cv.notify_all();
    }
  }
};

// Run one shard: an independent curl_multi loop that dispatches only the request indices
// owned by `worker_index` and writes their records into the shared, index-addressed
// `records` vector (distinct elements per worker, so no synchronisation is required).
void run_worker(std::size_t worker_index, long long quota, const ScenarioConfig& scenario,
                const RequestOptions& options, const std::vector<std::string>& warmup_bodies,
                const std::vector<std::string>& bodies,
                std::vector<RequestRecord>& warmup_records,
                std::vector<RequestRecord>& records, std::size_t workers,
                std::size_t warmup_total, std::size_t total, StartGate& gate,
                WorkerResult& result) {
  if (worker_index >= total && worker_index >= warmup_total) {
    gate.wait();
    return;
  }
  const std::size_t local_count =
      worker_index < total ? (total - worker_index + workers - 1) / workers : 0;
  const std::size_t warmup_local_count =
      worker_index < warmup_total
          ? (warmup_total - worker_index + workers - 1) / workers
          : 0;

  CURLM* multi = curl_multi_init();
  if (multi == nullptr) {
    result.failed = true;
    result.failure = "cannot create curl multi handle";
    gate.wait();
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
  const auto has_extra_header = [&options](std::string_view wanted) {
    for (const auto& entry : options.extra_headers) {
      if (to_lower_equal(entry.first, wanted)) {
        return true;
      }
    }
    return false;
  };
  bool headers_ok = true;
  if (!has_extra_header("content-type")) {
    headers_ok = append_header("Content-Type: application/json");
  }
  if (headers_ok && !has_extra_header("accept")) {
    headers_ok = append_header("Accept: text/event-stream");
  }
  if (headers_ok) {
    for (const auto& [name, value] : options.extra_headers) {
      if (!options.api_key.empty() && to_lower_equal(name, "authorization")) {
        continue;
      }
      // libcurl treats "Name:" / "Name: " as a request to remove a header; the
      // semicolon form is required to send an explicitly empty header value.
      const std::string line = value.empty() ? name + ";" : name + ": " + value;
      if (!append_header(line)) {
        headers_ok = false;
        break;
      }
    }
  }
  if (headers_ok && !has_extra_header("expect")) {
    headers_ok = append_header("Expect:");
  }
  if (headers_ok && !options.api_key.empty()) {
    headers_ok = append_header("Authorization: Bearer " + options.api_key);
  }
  if (!headers_ok) {
    curl_slist_free_all(headers);
    headers = nullptr;
    curl_multi_cleanup(multi);
    multi = nullptr;
    result.failed = true;
    result.failure = "cannot build curl headers";
    gate.wait();
    return;
  }

  // Easy handles are expensive to create; each worker recycles at most `quota` of them
  // (one per in-flight slot) via curl_easy_reset, which keeps the multi handle's
  // connection cache and therefore the HTTP/1.1 keep-alive sockets intact across both
  // the warmup and measured phases.
  std::vector<CURL*> idle_handles;
  idle_handles.reserve(static_cast<std::size_t>(quota));

  const auto run_phase = [&](const std::vector<std::string>& phase_bodies,
                             std::vector<RequestRecord>& phase_records,
                             std::size_t phase_local_count, Clock::time_point phase_start,
                             bool paced) {
    // Stable addresses for CURLOPT_PRIVATE: sized once, never reallocated during the phase.
    std::vector<Transfer> transfers(phase_local_count);
    std::vector<CURL*> handles(phase_local_count, nullptr);
    std::size_t next_local = 0;
    long long active = 0;
    std::size_t dispatched_since_perform = 0;

    // Is the globally scheduled depart time of `global_index` already reached? Unpaced
    // phases are always due. Reading `Clock::now()` per dispatch keeps the open-loop
    // schedule anchored to the shared run start, never to this worker's own progress.
    const auto is_due = [&](std::size_t global_index) {
      if (!paced || !scenario.arrival_rate_rps.has_value()) {
        return true;
      }
      const double elapsed_s = std::chrono::duration<double>(Clock::now() - phase_start).count();
      const double due_s = static_cast<double>(global_index) / *scenario.arrival_rate_rps;
      return elapsed_s >= due_s;
    };

    while (!result.failed) {
      // Dispatch: only while this worker has a free slot, and (when paced) only once the
      // request's globally scheduled depart time has passed. `started_at` is read here, so
      // queueing behind the concurrency limit never leaks into TTFT.
      while (next_local < phase_local_count && active < quota) {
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
        configure_handle(handle, options, phase_bodies[global_index], headers, transfer);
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
          const CURLMcode mc = curl_multi_perform(multi, &in_flight);
          if (mc != CURLM_OK) {
            result.failed = true;
            result.failure = std::string("curl_multi_perform failed: ") + curl_multi_strerror(mc);
            break;
          }
        }
      }
      if (result.failed) {
        break;
      }
      if (next_local >= phase_local_count && active == 0) {
        break;
      }

      int running = 0;
      const CURLMcode perform_rc = curl_multi_perform(multi, &running);
      if (perform_rc != CURLM_OK) {
        result.failed = true;
        result.failure =
            std::string("curl_multi_perform failed: ") + curl_multi_strerror(perform_rc);
        break;
      }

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
        finish_transfer(*transfer, message->data.result, status,
                        phase_records[transfer->index]);
        curl_multi_remove_handle(multi, handle);
        handles[(transfer->index - worker_index) / workers] = nullptr;
        idle_handles.push_back(handle);
        --active;
      }
      if (next_local >= phase_local_count && active == 0) {
        break;
      }

      // A freed slot with a due request must be dispatched now, not after an event-loop
      // sleep: when a whole wave completes at once the multi handle has no live sockets and
      // curl_multi_poll would block for the full kMaxWaitMs before the next wave starts.
      if (next_local < phase_local_count && active < quota &&
          is_due(shard_index(worker_index, next_local, workers))) {
        continue;
      }

      long wait_ms = kMaxWaitMs;
      if (paced && next_local < phase_local_count && scenario.arrival_rate_rps.has_value() &&
          active < quota) {
        const std::size_t global_index = shard_index(worker_index, next_local, workers);
        const double due_s = static_cast<double>(global_index) / *scenario.arrival_rate_rps -
                             std::chrono::duration<double>(Clock::now() - phase_start).count();
        const double raw_ms =
            due_s <= 0.0
                ? 0.0
                : std::clamp(std::ceil(due_s * 1000.0), 0.0, static_cast<double>(kMaxWaitMs));
        wait_ms = static_cast<long>(raw_ms);
      }
      long suggested_ms = kMaxWaitMs;
      if (curl_multi_timeout(multi, &suggested_ms) == CURLM_OK && suggested_ms >= 0) {
        wait_ms = std::min(wait_ms, suggested_ms);
      }
      wait_ms = std::clamp(wait_ms, 0L, kMaxWaitMs);
      int ready = 0;
      const CURLMcode poll_rc = curl_multi_poll(multi, nullptr, 0, static_cast<int>(wait_ms), &ready);
      if (poll_rc != CURLM_OK) {
        result.failed = true;
        result.failure = std::string("curl_multi_poll failed: ") + curl_multi_strerror(poll_rc);
        break;
      }
    }

    if (result.failed) {
      for (CURL* handle : handles) {
        if (handle != nullptr) {
          curl_multi_remove_handle(multi, handle);
          curl_easy_cleanup(handle);
        }
      }
    }
  };

  // Warmup: same worker threads, same curl_multi and same connection cache. Records and
  // timings are discarded; only the completion boundary matters.
  if (!result.failed && warmup_local_count > 0) {
    const Clock::time_point warmup_start = Clock::now();
    run_phase(warmup_bodies, warmup_records, warmup_local_count, warmup_start, false);
  }

  // Align all workers after warmup; the last arrival captures the shared measured start.
  const Clock::time_point measured_start = gate.wait();

  if (!result.failed && local_count > 0) {
    run_phase(bodies, records, local_count, measured_start, true);
  }
  result.finished_at = Clock::now();
  result.has_finished_at = true;

  for (CURL* handle : idle_handles) {
    curl_easy_cleanup(handle);
  }
  curl_multi_cleanup(multi);
  curl_slist_free_all(headers);
}

}  // namespace

std::optional<BenchmarkReport> run_benchmark(const ScenarioConfig& scenario,
                                             const std::string& target_url,
                                             const std::string& api_key, RunnerError* error) {
  RunnerError local;
  RunnerError& sink = error != nullptr ? *error : local;

  if (!validate_target_url(target_url, sink.message)) {
    return std::nullopt;
  }
  if (api_key.find('\r') != std::string::npos || api_key.find('\n') != std::string::npos ||
      api_key.find('\0') != std::string::npos) {
    sink.message = "api_key must not contain CR, LF, or NUL characters";
    return std::nullopt;
  }
  if (scenario.num_requests <= 0) {
    sink.message = "num_requests must be > 0, got " + std::to_string(scenario.num_requests);
    return std::nullopt;
  }
  if (scenario.max_concurrency <= 0) {
    sink.message =
        "max_concurrency must be > 0, got " + std::to_string(scenario.max_concurrency);
    return std::nullopt;
  }
  constexpr double kMaxTimeoutSeconds = 86400.0 * 365.0;
  if (!std::isfinite(scenario.timeout_s) || !(scenario.timeout_s > 0.0) ||
      scenario.timeout_s > kMaxTimeoutSeconds) {
    sink.message = "timeout_s must be a finite number > 0, got " +
                   std::to_string(scenario.timeout_s);
    return std::nullopt;
  }
  if (scenario.arrival_rate_rps.has_value() &&
      (!std::isfinite(*scenario.arrival_rate_rps) || !(*scenario.arrival_rate_rps > 0.0))) {
    sink.message = "arrival_rate_rps must be a finite number > 0 when set, got " +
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

  const std::size_t warmup_total =
      static_cast<std::size_t>(scenario.warmup_requests);
  std::vector<std::string> warmup_bodies;
  warmup_bodies.reserve(warmup_total);
  for (const std::string& prompt : generate_warmup_prompts(scenario)) {
    warmup_bodies.push_back(build_request_body(scenario, prompt));
  }
  std::vector<RequestRecord> warmup_records(warmup_total);
  std::vector<RequestRecord> records(total);

  const ShardPlan plan = plan_shards(total, max_concurrency, resolve_requested_workers());
  StartGate gate;
  gate.expected = plan.workers;
  std::vector<WorkerResult> results(plan.workers);
  std::vector<std::thread> threads;
  threads.reserve(plan.workers);

  try {
    for (std::size_t index = 0; index < plan.workers; ++index) {
      const long long quota = plan.quotas[index];
      threads.emplace_back([&, index, quota]() {
        run_worker(index, quota, scenario, options, warmup_bodies, bodies, warmup_records,
                   records, plan.workers, warmup_total, total, gate, results[index]);
      });
    }
  } catch (const std::system_error& exception) {
    gate.abort_to(threads.size());
    for (std::thread& thread : threads) {
      thread.join();
    }
    sink.message = std::string("cannot start worker thread: ") + exception.what();
    return std::nullopt;
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  Clock::time_point latest_finish = gate.start;
  for (const auto& worker_result : results) {
    if (worker_result.has_finished_at && worker_result.finished_at > latest_finish) {
      latest_finish = worker_result.finished_at;
    }
  }
  const double duration_s = std::chrono::duration<double>(latest_finish - gate.start).count();

  for (std::size_t index = 0; index < results.size(); ++index) {
    if (!results[index].failed) {
      continue;
    }
    sink.message = plan.workers > 1
                       ? "worker " + std::to_string(index) + ": " + results[index].failure
                       : results[index].failure;
    return std::nullopt;
  }

  return aggregate_report(scenario.name, target_url, records, duration_s);
}

}  // namespace infer_bench
