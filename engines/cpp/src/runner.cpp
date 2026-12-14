#include "runner.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json.hpp"
#include "report.hpp"
#include "sse.hpp"

namespace infer_bench {
namespace {

using Clock = std::chrono::steady_clock;

constexpr long kMaxWaitMs = 1000;
constexpr long kConnectTimeoutCeilingMs = 30000;

double elapsed_ms(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

// One in-flight transfer. Addresses are stable because transfers live in a preallocated
// vector of unique_ptr for the whole run, and the pointer is handed to curl via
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

  const std::vector<std::string> payloads = transfer->decoder.feed(std::string_view(data, total));
  for (const std::string& payload : payloads) {
    if (payload == sse::kDoneSentinel) {
      transfer->done_seen = true;
      transfer->done_at = Clock::now();
      return total;
    }
    json::ParseError parse_error;
    const auto event = json::parse(payload, &parse_error);
    if (!event.has_value()) {
      transfer->error = Transfer::LocalError::InvalidJson;
      return 0;
    }
    const sse::Content content = sse::extract_content(*event);
    if (content.status == sse::ContentStatus::ShapeError) {
      transfer->error = Transfer::LocalError::InvalidPayload;
      return 0;
    }
    if (!content.has_token()) {
      continue;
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
  }
  return total;
}

// Map one finished transfer onto a RequestRecord, classifying every failure explicitly.
// SPEC §5: only a stream that reached `[DONE]` may contribute latency samples.
void finish_transfer(const Transfer& transfer, CURLcode result, long status,
                     RequestRecord& record) {
  record.status_code = status > 0 ? std::optional<long>(status) : std::nullopt;

  if (transfer.done_seen) {
    record.ok = true;
    if (transfer.first_token_seen) {
      record.ttft_ms = elapsed_ms(transfer.started_at, transfer.first_token_at);
    }
    record.itl_ms = transfer.itl_ms;
    record.e2e_ms = elapsed_ms(transfer.started_at, transfer.done_at);
    record.output_tokens = transfer.output_tokens;
    return;
  }

  record.ok = false;
  record.ttft_ms = std::nullopt;
  record.e2e_ms = std::nullopt;
  record.output_tokens = 0;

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
  if (status > 0 && !(status >= 200 && status < 300)) {
    record.error_type = "http_" + std::to_string(status);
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
};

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

  CurlGlobal curl_global;
  if (!curl_global.ok) {
    sink.message = "cannot initialise libcurl";
    return std::nullopt;
  }

  const std::size_t total = static_cast<std::size_t>(scenario.num_requests);
  const long max_concurrency = static_cast<long>(scenario.max_concurrency);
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

  curl_slist* headers = nullptr;
  headers = curl_slist_append(headers, "Content-Type: application/json");
  headers = curl_slist_append(headers, "Accept: text/event-stream");
  if (!options.api_key.empty()) {
    headers = curl_slist_append(headers, ("Authorization: Bearer " + options.api_key).c_str());
  }

  CURLM* multi = curl_multi_init();
  if (multi == nullptr) {
    curl_slist_free_all(headers);
    sink.message = "cannot create curl multi handle";
    return std::nullopt;
  }
  curl_multi_setopt(multi, CURLMOPT_MAX_TOTAL_CONNECTIONS, max_concurrency);
  curl_multi_setopt(multi, CURLMOPT_MAXCONNECTS, max_concurrency);

  std::vector<std::unique_ptr<Transfer>> transfers;
  transfers.reserve(total);
  for (std::size_t index = 0; index < total; ++index) {
    auto transfer = std::make_unique<Transfer>();
    transfer->index = index;
    transfers.push_back(std::move(transfer));
  }
  std::vector<RequestRecord> records(total);
  // Handle bookkeeping so a mid-run failure cannot leak live easy handles.
  std::vector<CURL*> handles(total, nullptr);

  const auto start = Clock::now();
  const auto abort_run = [&](const std::string& message) {
    for (CURL* handle : handles) {
      if (handle != nullptr) {
        curl_multi_remove_handle(multi, handle);
        curl_easy_cleanup(handle);
      }
    }
    curl_multi_cleanup(multi);
    curl_slist_free_all(headers);
    sink.message = message;
  };

  std::size_t next_index = 0;
  long active = 0;
  bool failed = false;
  std::string failure;
  // Start in-flight connections while a large batch is still being prepared, instead of
  // serialising every dispatch before the first connect happens (the Python runner does
  // the same with its dispatch yield): otherwise the first handle would sit idle until
  // `max_concurrency` easy handles exist.
  constexpr std::size_t kPerformEvery = 32;
  std::size_t dispatched_since_perform = 0;

  while (!failed) {
    // Dispatch: only while a concurrency slot is free, and (when paced) only once the
    // request's scheduled depart time has passed. `started_at` is read here, so queueing
    // behind the concurrency limit never leaks into TTFT.
    while (next_index < total && active < max_concurrency) {
      if (scenario.arrival_rate_rps.has_value()) {
        const auto offset = std::chrono::duration<double>(static_cast<double>(next_index) /
                                                          *scenario.arrival_rate_rps);
        if (Clock::now() < start + std::chrono::duration_cast<Clock::duration>(offset)) {
          break;
        }
      }
      CURL* handle = curl_easy_init();
      if (handle == nullptr) {
        failed = true;
        failure = "curl_easy_init failed";
        break;
      }
      Transfer& transfer = *transfers[next_index];
      transfer.started_at = Clock::now();
      configure_handle(handle, options, bodies[next_index], headers, transfer);
      if (curl_multi_add_handle(multi, handle) != CURLM_OK) {
        curl_easy_cleanup(handle);
        failed = true;
        failure = "curl_multi_add_handle failed";
        break;
      }
      handles[next_index] = handle;
      ++next_index;
      ++active;
      if (++dispatched_since_perform >= kPerformEvery) {
        dispatched_since_perform = 0;
        int in_flight = 0;
        curl_multi_perform(multi, &in_flight);
      }
    }
    if (failed) {
      break;
    }
    if (next_index >= total && active == 0) {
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
      curl_easy_cleanup(handle);
      handles[transfer->index] = nullptr;
      --active;
    }
    if (next_index >= total && active == 0) {
      break;
    }

    long wait_ms = kMaxWaitMs;
    if (next_index < total && scenario.arrival_rate_rps.has_value() &&
        active < max_concurrency) {
      const double due_s = static_cast<double>(next_index) / *scenario.arrival_rate_rps -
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

  const double duration_s = std::chrono::duration<double>(Clock::now() - start).count();
  if (failed) {
    abort_run(failure);
    return std::nullopt;
  }

  curl_multi_cleanup(multi);
  curl_slist_free_all(headers);
  return aggregate_report(scenario.name, target_url, records, duration_s);
}

}  // namespace infer_bench
