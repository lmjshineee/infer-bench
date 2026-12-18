// Unit tests for the C++ engine's pure components (no libcurl, no network).
//
// Built with `-fsanitize=address,undefined`; every check below must pass with zero
// sanitizer reports. Coverage mirrors the acceptance contract in tasks/V1C-cpp-engine.md:
// SSE half/sticky chunk decoding, linear-interpolation percentiles, error isolation,
// goodput `rps`, and deterministic shared-prefix prompt generation.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../src/json.hpp"
#include "../src/metrics.hpp"
#include "../src/report.hpp"
#include "../src/scenario.hpp"
#include "../src/shard.hpp"
#include "../src/sse.hpp"
#include "../src/url.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expression);
    ++g_failures;
  }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __FILE__, __LINE__)

bool nearly(double actual, double expected, double tolerance = 1e-9) {
  return std::fabs(actual - expected) <= tolerance;
}

// ------------------------------------------------------------------ SSE decoding

void test_sse_sticky_chunk() {
  infer_bench::sse::Decoder decoder;
  const std::vector<std::string> payloads =
      decoder.feed("data: {\"a\":1}\n\ndata: [DONE]\n\n");
  CHECK(payloads.size() == 2);
  CHECK(payloads[0] == "{\"a\":1}");
  CHECK(payloads[1] == "[DONE]");
  CHECK(decoder.buffered_bytes() == 0);
}

void test_sse_half_line_reassembles() {
  infer_bench::sse::Decoder decoder;
  CHECK(decoder.feed("data: {\"choi").empty());
  CHECK(decoder.buffered_bytes() > 0);
  CHECK(decoder.feed("ces\":[{\"delta\":{\"content\":\"tok\"}}]}\n\n").size() == 1);
  CHECK(decoder.buffered_bytes() == 0);

  // A trailing line without its newline must never be emitted: it is a truncated frame.
  infer_bench::sse::Decoder truncated;
  const std::vector<std::string> payloads = truncated.feed("data: {\"a\":1}\n\ndata: {\"b\"");
  CHECK(payloads.size() == 1);
  CHECK(payloads[0] == "{\"a\":1}");
  CHECK(truncated.buffered_bytes() == std::string("data: {\"b\"").size());
}

void test_sse_byte_at_a_time_and_utf8() {
  const std::string raw =
      "data: {\"x\":\"\xe4\xbd\xa0\xe5\xa5\xbd\"}\n\ndata: [DONE]\n\n";
  infer_bench::sse::Decoder decoder;
  std::vector<std::string> payloads;
  for (const char byte : raw) {
    const std::vector<std::string> emitted = decoder.feed(std::string_view(&byte, 1));
    payloads.insert(payloads.end(), emitted.begin(), emitted.end());
  }
  CHECK(payloads.size() == 2);
  CHECK(payloads[0] == "{\"x\":\"\xe4\xbd\xa0\xe5\xa5\xbd\"}");
  CHECK(payloads[1] == "[DONE]");
  CHECK(decoder.buffered_bytes() == 0);
}

void test_sse_ignores_comments_and_foreign_fields() {
  infer_bench::sse::Decoder decoder;
  const std::vector<std::string> payloads = decoder.feed(
      ": keep-alive\r\n\r\nevent: ping\r\nid: 7\r\nretry: 100\r\ndata:\r\ndata:  {\"k\":2}  "
      "\r\n\r\ndata: [DONE]\r\n\r\n");
  CHECK(payloads.size() == 2);
  CHECK(payloads[0] == "{\"k\":2}");
  CHECK(payloads[1] == "[DONE]");
  CHECK(decoder.buffered_bytes() == 0);

  // An empty chunk is a no-op, not an end-of-stream signal.
  infer_bench::sse::Decoder quiet;
  CHECK(quiet.feed("").empty());
  CHECK(quiet.feed(std::string_view()).empty());
}

void test_sse_multiple_frames_in_one_chunk_with_split_boundary() {
  infer_bench::sse::Decoder decoder;
  std::vector<std::string> payloads = decoder.feed("data: 1\ndata: 2\ndata: 3\ndata: ");
  CHECK(payloads.size() == 3);
  payloads = decoder.feed("4\n");
  CHECK(payloads.size() == 1);
  CHECK(payloads[0] == "4");
}

// ------------------------------------------------------------------ JSON chunk payloads

void test_json_roundtrip_and_escapes() {
  const auto value = infer_bench::json::parse(
      "{\"a\":[1,2.5,-3e2,true,false,null],\"b\":\"x\\\"y\\\\z\\n\\u4f60\\u597d\"}");
  CHECK(value.has_value());
  if (!value.has_value()) {
    return;
  }
  CHECK(value->is_object());
  const infer_bench::json::Value* array = value->find("a");
  CHECK(array != nullptr && array->is_array() && array->size() == 6);
  if (array != nullptr && array->size() == 6) {
    CHECK(array->at(0).as_number() == 1.0);
    CHECK(nearly(array->at(1).as_number(), 2.5));
    CHECK(nearly(array->at(2).as_number(), -300.0));
    CHECK(array->at(4).type() == infer_bench::json::Type::Boolean);
  }
  const infer_bench::json::Value* text = value->find("b");
  CHECK(text != nullptr && text->is_string());
  if (text != nullptr) {
    CHECK(text->as_string() == "x\"y\\z\n\xe4\xbd\xa0\xe5\xa5\xbd");
  }

  const auto emoji = infer_bench::json::parse("\"\\ud83d\\ude00\"");
  CHECK(emoji.has_value() && emoji->as_string() == "\xf0\x9f\x98\x80");
}

void test_json_rejects_malformed_documents() {
  const char* invalid[] = {
      "",
      "   ",
      "{",
      "{\"a\":}",
      "{\"a\" 1}",
      "{\"a\":1,}",
      "[1,]",
      "01",
      "1.",
      "-",
      "\"unterminated",
      "\"bad \\q escape\"",
      "{\"a\":1} trailing",
      "nul",
      "tru",
      "\"\\ud800\"",  // lone high surrogate
      "[1 2]",
  };
  for (const char* text : invalid) {
    CHECK(!infer_bench::json::parse(text).has_value());
  }

  // Recursion is bounded: a hostile deeply nested payload must not overflow the stack.
  std::string deep(200, '[');
  deep += std::string(200, ']');
  CHECK(!infer_bench::json::parse(deep).has_value());
}

void test_json_duplicate_keys_last_wins() {
  const auto value = infer_bench::json::parse("{\"k\":1,\"k\":2}");
  CHECK(value.has_value());
  if (value.has_value()) {
    const infer_bench::json::Value* member = value->find("k");
    CHECK(member != nullptr && member->as_number() == 2.0);
  }
}

void test_extract_content_shapes() {
  using infer_bench::sse::ContentStatus;
  const auto status_of = [](const char* document) {
    const auto value = infer_bench::json::parse(document);
    if (!value.has_value()) {
      return ContentStatus::ShapeError;
    }
    return infer_bench::sse::extract_content(*value).status;
  };

  CHECK(status_of("{\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}") == ContentStatus::Token);
  CHECK(status_of("{\"choices\":[{\"delta\":{\"content\":\"\"}}]}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":[{\"delta\":{}}]}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":[{\"delta\":{\"content\":null}}]}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":[{\"delta\":null}]}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":[]}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":null}") == ContentStatus::NoToken);
  CHECK(status_of("{\"prompt_tokens\":3}") == ContentStatus::NoToken);
  CHECK(status_of("{\"choices\":{}}") == ContentStatus::ShapeError);
  CHECK(status_of("{\"choices\":[1]}") == ContentStatus::ShapeError);
  CHECK(status_of("{\"choices\":[{\"delta\":{\"content\":7}}]}") == ContentStatus::ShapeError);
  CHECK(status_of("[1,2]") == ContentStatus::ShapeError);

  const auto value = infer_bench::json::parse("{\"choices\":[{\"delta\":{\"content\":\"ab\"}}]}");
  CHECK(value.has_value());
  if (value.has_value()) {
    const infer_bench::sse::Content content = infer_bench::sse::extract_content(*value);
    CHECK(content.has_token());
    CHECK(content.content == "ab");
  }
}

// ------------------------------------------------------------------ multithread sharding

void test_shard_plan_partitions_global_concurrency() {
  // 6000 requests x 200 concurrency split over 8 workers: quotas are balanced and their
  // sum is exactly the global limit, so no shard can exceed the concurrency contract.
  const infer_bench::ShardPlan plan = infer_bench::plan_shards(6000, 200, 8);
  CHECK(plan.workers == 8);
  CHECK(plan.quotas.size() == 8);
  long long quota_sum = 0;
  long long quota_min = plan.quotas.front();
  long long quota_max = plan.quotas.front();
  for (const long long quota : plan.quotas) {
    CHECK(quota >= 1);
    quota_sum += quota;
    quota_min = std::min(quota_min, quota);
    quota_max = std::max(quota_max, quota);
  }
  CHECK(quota_sum == 200);
  CHECK(quota_max - quota_min <= 1);

  // Round-robin ownership covers every request index exactly once.
  std::vector<int> owners(6000, 0);
  for (std::size_t worker = 0; worker < plan.workers; ++worker) {
    const std::size_t local_count = (6000 - worker + plan.workers - 1) / plan.workers;
    for (std::size_t local = 0; local < local_count; ++local) {
      const std::size_t index = infer_bench::shard_index(worker, local, plan.workers);
      CHECK(index < 6000);
      ++owners[index];
    }
  }
  for (const int count : owners) {
    CHECK(count == 1);
  }

  // The worker count is clamped to [1, min(max_concurrency, total_requests)].
  CHECK(infer_bench::plan_shards(3, 200, 8).workers == 3);
  CHECK(infer_bench::plan_shards(6000, 2, 8).workers == 2);
  CHECK(infer_bench::plan_shards(6000, 200, 0).workers == 200);  // auto == ceiling
  CHECK(infer_bench::plan_shards(6000, 200, -4).workers == 200);
  CHECK(infer_bench::plan_shards(0, 200, 8).workers == 0);
  CHECK(infer_bench::plan_shards(10, 0, 8).workers == 0);

  // Sweep: for every shape the quotas stay >= 1 and sum to the global limit.
  for (long long concurrency = 1; concurrency <= 128; ++concurrency) {
    for (long long requested = 1; requested <= 16; ++requested) {
      const infer_bench::ShardPlan swept = infer_bench::plan_shards(1000, concurrency, requested);
      CHECK(swept.workers >= 1);
      CHECK(swept.workers <= static_cast<std::size_t>(concurrency));
      long long sum = 0;
      for (const long long quota : swept.quotas) {
        CHECK(quota >= 1);
        sum += quota;
      }
      CHECK(sum == concurrency);
      CHECK(swept.quotas.size() == swept.workers);
    }
  }
}

void test_concurrent_record_aggregation() {
  // Mirrors the runner: every worker writes a disjoint set of slots in one shared record
  // vector, so the single-threaded aggregation must observe each request exactly once
  // (this is also what the ASan/UBSan build exercises for the threaded aggregation path).
  constexpr std::size_t kWorkers = 8;
  constexpr std::size_t kRequests = 4000;
  std::vector<infer_bench::RequestRecord> records(kRequests);
  std::vector<std::thread> threads;
  threads.reserve(kWorkers);
  for (std::size_t worker = 0; worker < kWorkers; ++worker) {
    threads.emplace_back([&records, worker]() {
      const std::size_t local_count = (kRequests - worker + kWorkers - 1) / kWorkers;
      for (std::size_t local = 0; local < local_count; ++local) {
        const std::size_t index = infer_bench::shard_index(worker, local, kWorkers);
        infer_bench::RequestRecord& record = records[index];
        record.ok = true;
        record.ttft_ms = static_cast<double>(index % 100) + 1.0;
        record.itl_ms = {1.0, 2.0};
        record.e2e_ms = 10.0;
        record.output_tokens = 3;
        record.status_code = 200;
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  const infer_bench::BenchmarkReport report =
      infer_bench::aggregate_report("concurrent", "http://target", records, 2.0);
  CHECK(report.total_requests == static_cast<long long>(kRequests));
  CHECK(report.completed_requests == static_cast<long long>(kRequests));
  CHECK(report.failed_requests == 0);
  CHECK(report.ttft_ms.has_value());
  if (report.ttft_ms.has_value()) {
    CHECK(report.ttft_ms->count == static_cast<long long>(kRequests));
    CHECK(nearly(report.ttft_ms->min, 1.0));
    CHECK(nearly(report.ttft_ms->max, 100.0));
  }
  // 4000 successes x 3 tokens over 2s.
  CHECK(nearly(report.output_tokens_per_sec, static_cast<double>(kRequests) * 3.0 / 2.0));
}

// ------------------------------------------------------------------ percentiles

void test_percentile_linear_interpolation() {
  const std::vector<double> even{1.0, 2.0, 3.0, 4.0};
  CHECK(nearly(infer_bench::percentile(even, 0.0), 1.0));
  CHECK(nearly(infer_bench::percentile(even, 50.0), 2.5));
  CHECK(nearly(infer_bench::percentile(even, 95.0), 3.85));
  CHECK(nearly(infer_bench::percentile(even, 99.0), 3.97));
  CHECK(nearly(infer_bench::percentile(even, 100.0), 4.0));

  const std::vector<double> odd{10.0, 20.0, 30.0, 40.0, 50.0};
  CHECK(nearly(infer_bench::percentile(odd, 50.0), 30.0));
  CHECK(nearly(infer_bench::percentile(odd, 95.0), 48.0));
  CHECK(nearly(infer_bench::percentile(odd, 99.0), 49.6));

  const std::vector<double> single{7.0};
  CHECK(nearly(infer_bench::percentile(single, 95.0), 7.0));
}

void test_compute_latency_stats() {
  CHECK(!infer_bench::compute_latency_stats({}).has_value());

  const auto stats = infer_bench::compute_latency_stats({4.0, 1.0, 3.0, 2.0});
  CHECK(stats.has_value());
  if (!stats.has_value()) {
    return;
  }
  CHECK(stats->count == 4);
  CHECK(nearly(stats->mean, 2.5));
  CHECK(nearly(stats->p50, 2.5));
  CHECK(nearly(stats->p95, 3.85));
  CHECK(nearly(stats->p99, 3.97));
  CHECK(nearly(stats->min, 1.0));
  CHECK(nearly(stats->max, 4.0));
}

// ------------------------------------------------------------------ error isolation

void test_error_isolation() {
  std::vector<infer_bench::RequestRecord> records;

  infer_bench::RequestRecord first;
  first.ok = true;
  first.ttft_ms = 10.0;
  first.itl_ms = {1.0, 2.0};
  first.e2e_ms = 20.0;
  first.output_tokens = 3;
  first.status_code = 200;
  records.push_back(first);

  infer_bench::RequestRecord second;
  second.ok = true;
  second.ttft_ms = 30.0;
  second.itl_ms = {3.0};
  second.e2e_ms = 40.0;
  second.output_tokens = 2;
  second.status_code = 200;
  records.push_back(second);

  // A failure that *did* observe tokens before breaking must not contribute anything.
  infer_bench::RequestRecord partial;
  partial.ok = false;
  partial.ttft_ms = 9999.0;
  partial.itl_ms = {9999.0};
  partial.e2e_ms = 9999.0;
  partial.output_tokens = 99;
  partial.error_type = "incomplete_stream";
  partial.status_code = 200;
  records.push_back(partial);

  infer_bench::RequestRecord http_error;
  http_error.ok = false;
  http_error.error_type = "http_503";
  http_error.status_code = 503;
  records.push_back(http_error);

  // An unset error_type must still be counted, never silently dropped.
  infer_bench::RequestRecord anonymous;
  anonymous.ok = false;
  records.push_back(anonymous);

  const infer_bench::BenchmarkReport report =
      infer_bench::aggregate_report("scenario", "http://target", records, 2.0);

  CHECK(report.total_requests == 5);
  CHECK(report.completed_requests == 2);
  CHECK(report.failed_requests == 3);
  CHECK(nearly(report.error_rate, 0.6));
  CHECK(nearly(report.duration_s, 2.0));

  CHECK(report.ttft_ms.has_value());
  if (report.ttft_ms.has_value()) {
    CHECK(report.ttft_ms->count == 2);
    CHECK(nearly(report.ttft_ms->min, 10.0));
    CHECK(nearly(report.ttft_ms->max, 30.0));
    CHECK(nearly(report.ttft_ms->mean, 20.0));
  }
  CHECK(report.itl_ms.has_value());
  if (report.itl_ms.has_value()) {
    // Three ITL samples from the two successful requests only.
    CHECK(report.itl_ms->count == 3);
    CHECK(nearly(report.itl_ms->min, 1.0));
    CHECK(nearly(report.itl_ms->max, 3.0));
  }
  CHECK(report.e2e_ms.has_value());
  if (report.e2e_ms.has_value()) {
    CHECK(report.e2e_ms->count == 2);
    CHECK(nearly(report.e2e_ms->max, 40.0));
  }

  CHECK(report.errors.size() == 3);
  const auto incomplete = report.errors.find("incomplete_stream");
  CHECK(incomplete != report.errors.end() && incomplete->second == 1);
  const auto http = report.errors.find("http_503");
  CHECK(http != report.errors.end() && http->second == 1);
  const auto unknown = report.errors.find(infer_bench::kUnknownErrorType);
  CHECK(unknown != report.errors.end() && unknown->second == 1);
}

// ------------------------------------------------------------------ goodput / rates

void test_goodput_rps_and_token_rate() {
  std::vector<infer_bench::RequestRecord> records;
  for (int index = 0; index < 3; ++index) {
    infer_bench::RequestRecord record;
    record.ok = true;
    record.ttft_ms = 1.0;
    record.e2e_ms = 2.0;
    record.output_tokens = 4;
    records.push_back(record);
  }
  for (int index = 0; index < 3; ++index) {
    infer_bench::RequestRecord record;
    record.ok = false;
    record.error_type = "timeout";
    records.push_back(record);
  }

  const auto report = infer_bench::aggregate_report("goodput", "http://target", records, 2.0);
  // goodput, not dispatch rate: 3 successes over 2 seconds, never 6/2.
  CHECK(nearly(report.rps, 1.5));
  CHECK(nearly(report.output_tokens_per_sec, 6.0));
  CHECK(nearly(report.error_rate, 0.5));

  // A zero duration must report 0 instead of dividing by zero.
  const auto zero = infer_bench::aggregate_report("goodput", "http://target", records, 0.0);
  CHECK(zero.rps == 0.0);
  CHECK(zero.output_tokens_per_sec == 0.0);
  CHECK(zero.duration_s == 0.0);

  const auto empty = infer_bench::aggregate_report("empty", "http://target", {}, 1.0);
  CHECK(empty.total_requests == 0);
  CHECK(empty.error_rate == 0.0);
  CHECK(!empty.ttft_ms.has_value());
  CHECK(!empty.itl_ms.has_value());
  CHECK(empty.errors.empty());
}

// ------------------------------------------------------------------ prompts

void test_prompt_generation_is_deterministic() {
  infer_bench::ScenarioConfig scenario;
  scenario.num_requests = 20;
  scenario.prompt_chars = 128;
  scenario.shared_prefix_ratio = 0.5;
  scenario.seed = 42;

  const std::vector<std::string> first = infer_bench::generate_prompts(scenario);
  const std::vector<std::string> second = infer_bench::generate_prompts(scenario);
  CHECK(first.size() == 20);
  CHECK(first == second);

  for (const std::string& prompt : first) {
    CHECK(prompt.size() == 128);
  }
  // ceil(20 * 0.5) == 10 prompts share the identical 64-character block.
  const std::string shared = first.front().substr(0, 64);
  for (std::size_t index = 0; index < 10; ++index) {
    CHECK(first[index].substr(0, 64) == shared);
  }
  for (std::size_t index = 10; index < first.size(); ++index) {
    CHECK(first[index].substr(0, 64) != shared);
  }
  // The unique prompts never collide with each other in their first 64 characters.
  for (std::size_t left = 10; left < first.size(); ++left) {
    for (std::size_t right = left + 1; right < first.size(); ++right) {
      CHECK(first[left].substr(0, 64) != first[right].substr(0, 64));
    }
  }

  // A different seed produces different text (the generator is not degenerate).
  infer_bench::ScenarioConfig other = scenario;
  other.seed = 43;
  CHECK(infer_bench::generate_prompts(other) != first);
}

void test_prompt_generation_edge_ratios() {
  infer_bench::ScenarioConfig scenario;
  scenario.num_requests = 5;
  scenario.prompt_chars = 10;  // below the contract minimum
  scenario.shared_prefix_ratio = 0.0;
  const std::vector<std::string> unique = infer_bench::generate_prompts(scenario);
  CHECK(unique.size() == 5);
  for (const std::string& prompt : unique) {
    // The 64-character shared-prefix contract wins over the length target.
    CHECK(prompt.size() == static_cast<std::size_t>(infer_bench::kMinSharedPrefixChars));
  }

  scenario.shared_prefix_ratio = 1.0;
  scenario.prompt_chars = 100;
  const std::vector<std::string> all_shared = infer_bench::generate_prompts(scenario);
  for (const std::string& prompt : all_shared) {
    CHECK(prompt.size() == 100);
    CHECK(prompt.substr(0, 64) == all_shared.front().substr(0, 64));
  }
}

// ------------------------------------------------------------------ scenario YAML

void test_scenario_defaults_and_high_conc() {
  infer_bench::ScenarioError error;
  const auto defaults = infer_bench::parse_scenario("name: demo\n", &error);
  CHECK(defaults.has_value());
  if (defaults.has_value()) {
    CHECK(defaults->name == "demo");
    CHECK(defaults->model == "mock-llm");
    CHECK(defaults->num_requests == 10);
    CHECK(defaults->max_concurrency == 4);
    CHECK(!defaults->arrival_rate_rps.has_value());
    CHECK(defaults->prompt_chars == 128);
    CHECK(defaults->shared_prefix_ratio == 0.0);
    CHECK(defaults->max_tokens == 8);
    CHECK(nearly(defaults->timeout_s, 10.0));
    CHECK(defaults->seed == 42);
  }

  // Mirrors scenarios/v1_high_conc.yaml.
  const std::string yaml =
      "name: v1-high-conc\n"
      "model: mock-llm\n"
      "num_requests: 600\n"
      "max_concurrency: 200\n"
      "arrival_rate_rps: null\n"
      "prompt_chars: 128\n"
      "shared_prefix_ratio: 0.5\n"
      "max_tokens: 8\n"
      "timeout_s: 15.0\n"
      "seed: 42\n";
  const auto scenario = infer_bench::parse_scenario(yaml, &error);
  CHECK(scenario.has_value());
  if (scenario.has_value()) {
    CHECK(scenario->name == "v1-high-conc");
    CHECK(scenario->num_requests == 600);
    CHECK(scenario->max_concurrency == 200);
    CHECK(!scenario->arrival_rate_rps.has_value());
    CHECK(nearly(scenario->shared_prefix_ratio, 0.5));
    CHECK(nearly(scenario->timeout_s, 15.0));
  }
}

void test_scenario_rejects_bad_input() {
  infer_bench::ScenarioError error;
  const char* invalid[] = {
      "",                                             // empty document
      "nmu_requests: 3\nname: x\n",                   // unknown field
      "model: mock-llm\n",                            // missing name
      "name: x\nnum_requests: 1.5\n",                 // float where int is required
      "name: x\nnum_requests: true\n",                // bool where int is required
      "name: x\nnum_requests: 0\n",                   // invariant
      "name: x\nmax_concurrency: -1\n",               // invariant
      "name: x\nshared_prefix_ratio: 1.5\n",          // invariant
      "name: x\nprompt_chars: 0\n",                   // invariant
      "name: x\nmax_tokens: 0\n",                     // invariant
      "name: x\ntimeout_s: 0\n",                      // invariant
      "name: x\narrival_rate_rps: 0\n",               // invariant
      "name: x\n  nested: 1\n",                       // indented / nested
      "- name\n",                                     // sequence, not a mapping
      "just-a-string\n",                              // not a key/value pair
      "name:\n",                                      // empty required string
  };
  for (const char* text : invalid) {
    const auto scenario = infer_bench::parse_scenario(text, &error);
    CHECK(!scenario.has_value());
    CHECK(!error.message.empty());
  }
}

void test_scenario_parses_comments_and_quotes() {
  infer_bench::ScenarioError error;
  const auto scenario = infer_bench::parse_scenario(
      "# leading comment\n"
      "name: \"quoted name\"   # trailing comment\n"
      "model: 'mock-llm'\n"
      "num_requests: 12\n"
      "max_concurrency: 3\n"
      "arrival_rate_rps: 4.5\n"
      "seed: -7\n",
      &error);
  CHECK(scenario.has_value());
  if (scenario.has_value()) {
    CHECK(scenario->name == "quoted name");
    CHECK(scenario->model == "mock-llm");
    CHECK(scenario->num_requests == 12);
    CHECK(scenario->max_concurrency == 3);
    CHECK(scenario->arrival_rate_rps.has_value() && nearly(*scenario->arrival_rate_rps, 4.5));
    CHECK(scenario->seed == -7);
  }
}

// ------------------------------------------------------------------ report JSON

void test_report_json_shape() {
  std::vector<infer_bench::RequestRecord> records;
  infer_bench::RequestRecord record;
  record.ok = true;
  record.ttft_ms = 12.5;
  record.itl_ms = {1.5, 2.5};
  record.e2e_ms = 20.0;
  record.output_tokens = 3;
  records.push_back(record);
  infer_bench::RequestRecord failed;
  failed.error_type = "timeout";
  records.push_back(failed);

  const infer_bench::BenchmarkReport report =
      infer_bench::aggregate_report("scenario", "http://127.0.0.1:1234", records, 4.0);
  const std::string document = infer_bench::render_report_json(report);
  CHECK(!document.empty());
  CHECK(document.back() == '\n');
  CHECK(document.rfind("{\n", 0) == 0);

  const auto parsed = infer_bench::json::parse(document);
  CHECK(parsed.has_value());
  if (!parsed.has_value()) {
    return;
  }
  const infer_bench::json::Value* scenario = parsed->find("scenario");
  CHECK(scenario != nullptr && scenario->as_string() == "scenario");
  const infer_bench::json::Value* total = parsed->find("total_requests");
  CHECK(total != nullptr && total->as_number() == 2.0);
  const infer_bench::json::Value* completed = parsed->find("completed_requests");
  CHECK(completed != nullptr && completed->as_number() == 1.0);
  const infer_bench::json::Value* failed_requests = parsed->find("failed_requests");
  CHECK(failed_requests != nullptr && failed_requests->as_number() == 1.0);
  const infer_bench::json::Value* rps = parsed->find("rps");
  CHECK(rps != nullptr && nearly(rps->as_number(), 0.25));
  const infer_bench::json::Value* ttft = parsed->find("ttft_ms");
  CHECK(ttft != nullptr && ttft->is_object());
  if (ttft != nullptr && ttft->is_object()) {
    const infer_bench::json::Value* count = ttft->find("count");
    CHECK(count != nullptr && count->as_number() == 1.0);
    const infer_bench::json::Value* p50 = ttft->find("p50");
    CHECK(p50 != nullptr && nearly(p50->as_number(), 12.5));
  }
  const infer_bench::json::Value* itl = parsed->find("itl_ms");
  CHECK(itl != nullptr && itl->is_object());
  if (itl != nullptr && itl->is_object()) {
    const infer_bench::json::Value* count = itl->find("count");
    CHECK(count != nullptr && count->as_number() == 2.0);
  }
  const infer_bench::json::Value* errors = parsed->find("errors");
  CHECK(errors != nullptr && errors->is_object());
  if (errors != nullptr && errors->is_object()) {
    const infer_bench::json::Value* timeout = errors->find("timeout");
    CHECK(timeout != nullptr && timeout->as_number() == 1.0);
  }

  // An all-failure report must emit `null` latency blocks, not fabricated numbers.
  std::vector<infer_bench::RequestRecord> only_failures(1);
  const auto empty_report =
      infer_bench::aggregate_report("scenario", "http://target", only_failures, 1.0);
  const std::string empty_document = infer_bench::render_report_json(empty_report);
  CHECK(empty_document.find("\"ttft_ms\": null") != std::string::npos);
  CHECK(empty_document.find("\"itl_ms\": null") != std::string::npos);
  CHECK(empty_document.find("\"e2e_ms\": null") != std::string::npos);
  CHECK(empty_document.find("\"errors\": {\n    \"unknown\": 1\n  }") != std::string::npos);
}

void test_json_number_formatting() {
  CHECK(infer_bench::format_json_number(0.0) == "0");
  CHECK(infer_bench::format_json_number(2.5) == "2.5");
  CHECK(infer_bench::format_json_number(-3.0) == "-3");
  CHECK(infer_bench::format_json_number(1e300).find('e') != std::string::npos);
  CHECK(infer_bench::format_json_number(0.1) == "0.1");
  const std::string round_trip = infer_bench::format_json_number(1.0 / 3.0);
  CHECK(std::stod(round_trip) == 1.0 / 3.0);
  CHECK(infer_bench::format_json_number(std::nan("")) == "null");
  CHECK(infer_bench::format_json_number(HUGE_VAL) == "null");
}

void test_chat_completions_url_join() {
  CHECK(infer_bench::chat_completions_url("http://127.0.0.1:8080") ==
        "http://127.0.0.1:8080/v1/chat/completions");
  CHECK(infer_bench::chat_completions_url("http://127.0.0.1:8080/") ==
        "http://127.0.0.1:8080/v1/chat/completions");
  CHECK(infer_bench::chat_completions_url("http://127.0.0.1:8080///") ==
        "http://127.0.0.1:8080/v1/chat/completions");
}

// ------------------------------------------------------------------ v3 scenario + usage

void test_scenario_v3_defaults_and_mapping() {
  infer_bench::ScenarioError error;
  const auto defaults = infer_bench::parse_scenario("name: v3\n", &error);
  CHECK(defaults.has_value());
  if (defaults.has_value()) {
    CHECK(defaults->warmup_requests == 0);
    CHECK(!defaults->include_usage);
    CHECK(defaults->extra_headers.empty());
  }

  const auto scenario = infer_bench::parse_scenario(
      "name: v3-real-target\n"
      "num_requests: 8\n"
      "max_concurrency: 4\n"
      "warmup_requests: 2\n"
      "include_usage: true\n"
      "extra_headers:\n"
      "  X-Tenant-Id: bench-v3\n"
      "  X-Trace-Tag: real-target\n",
      &error);
  CHECK(scenario.has_value());
  if (scenario.has_value()) {
    CHECK(scenario->warmup_requests == 2);
    CHECK(scenario->include_usage);
    CHECK(scenario->extra_headers.size() == 2);
    CHECK(scenario->extra_headers.at("X-Tenant-Id") == "bench-v3");
    CHECK(scenario->extra_headers.at("X-Trace-Tag") == "real-target");
  }

  const auto quoted = infer_bench::parse_scenario(
      "name: quoted-headers\n"
      "extra_headers:\n"
      "  X-A: \"quoted value\"\n"
      "  'X-B': 'single value'\n"
      "  X-C: plain-value # trailing comment\n"
      "  X-Empty: \"\"\n"
      "\n"
      "  # comment inside the mapping\n",
      &error);
  CHECK(quoted.has_value());
  if (quoted.has_value()) {
    CHECK(quoted->extra_headers.at("X-A") == "quoted value");
    CHECK(quoted->extra_headers.at("X-B") == "single value");
    CHECK(quoted->extra_headers.at("X-C") == "plain-value");
    CHECK(quoted->extra_headers.at("X-Empty").empty());
  }

  const auto four_space = infer_bench::parse_scenario(
      "name: four-space-indent\n"
      "extra_headers:\n"
      "    X-Four-A: alpha\n"
      "    X-Four-B: \"beta\"\n",
      &error);
  CHECK(four_space.has_value());
  if (four_space.has_value()) {
    CHECK(four_space->extra_headers.size() == 2);
    CHECK(four_space->extra_headers.at("X-Four-A") == "alpha");
    CHECK(four_space->extra_headers.at("X-Four-B") == "beta");
  }

  const char* empty_forms[] = {
      "name: inline\nextra_headers: {}\n",
      "name: explicit-null\nextra_headers: null\n",
      "name: tilde\nextra_headers: ~\n",
      "name: empty\nextra_headers:\n",
      "name: comment\nextra_headers: {} # empty\n",
  };
  for (const char* document : empty_forms) {
    const auto parsed = infer_bench::parse_scenario(document, &error);
    CHECK(parsed.has_value());
    if (parsed.has_value()) {
      CHECK(parsed->extra_headers.empty());
    }
  }
}

void test_scenario_v3_rejects_bad_input() {
  infer_bench::ScenarioError error;
  const char* invalid[] = {
      "name: x\nwarmup_requests: -1\n",
      "name: x\nwarmup_requests: true\n",
      "name: x\nwarmup_requests: 1.5\n",
      "name: x\nwarmup_requests: nope\n",
      "name: x\ninclude_usage: \"true\"\n",
      "name: x\ninclude_usage: 1\n",
      "name: x\ninclude_usage: yes\n",
      "name: x\ninclude_usage:\n",
      "name: x\nextra_headers: [\"bad\"]\n",
      "name: x\nextra_headers: {X: y}\n",
      "name: x\nextra_headers:\n  \"\": val\n",
      "name: x\nextra_headers:\n  X-Num: 123\n",
      "name: x\nextra_headers:\n  X-Flag: true\n",
      "name: x\nextra_headers:\n  \"X-Bad\\r\": ok\n",
      "name: x\nextra_headers:\n  X-Bad: \"line1\\nline2\"\n",
      "name: x\nextra_headers:\n  X-Empty:\n",
      "name: x\nextra_headers:\n  X-A: v\n    X-B: w\n",
      "name: x\nextra_headers:\n    X-A: v\n  X-B: w\n",
      "name: x\nextra_headers:\n\tX-Tab: v\n",
      "name: x\nextra_headers:\n    X-A: v\n\tX-B: w\n",
      "name: x\nextra_headers: null\n  X-Child: v\n",
      "name: x\nextra_headers: {}\n  X-Child: v\n",
      "name: x\nother:\n  k: v\n",
  };
  for (const char* text : invalid) {
    const auto scenario = infer_bench::parse_scenario(text, &error);
    CHECK(!scenario.has_value());
    CHECK(!error.message.empty());
  }
}

void test_generate_warmup_prompts() {
  infer_bench::ScenarioConfig scenario;
  scenario.num_requests = 4;
  scenario.prompt_chars = 128;
  scenario.shared_prefix_ratio = 0.5;
  scenario.seed = 99;

  const std::vector<std::string> measured_before = infer_bench::generate_prompts(scenario);
  CHECK(infer_bench::generate_warmup_prompts(scenario).empty());

  scenario.warmup_requests = 3;
  const std::vector<std::string> first = infer_bench::generate_warmup_prompts(scenario);
  const std::vector<std::string> second = infer_bench::generate_warmup_prompts(scenario);
  CHECK(first.size() == 3);
  CHECK(first == second);
  for (const std::string& prompt : first) {
    CHECK(prompt.rfind("warmup-", 0) == 0);
  }
  CHECK(infer_bench::generate_prompts(scenario) == measured_before);

  scenario.seed = 100;
  CHECK(infer_bench::generate_warmup_prompts(scenario) != first);

  scenario.seed = 99;
  scenario.prompt_chars = 10;  // below the 64-character minimum
  const std::vector<std::string> short_prompts = infer_bench::generate_warmup_prompts(scenario);
  CHECK(short_prompts.size() == 3);
  for (const std::string& prompt : short_prompts) {
    CHECK(prompt.size() == infer_bench::kMinSharedPrefixChars);
  }
}

void test_extract_usage_validation() {
  using infer_bench::sse::Usage;
  using infer_bench::sse::UsageStatus;
  const auto usage_of = [](const char* document) {
    const auto value = infer_bench::json::parse(document);
    if (!value.has_value()) {
      Usage invalid;
      invalid.status = UsageStatus::Invalid;
      return invalid;
    }
    return infer_bench::sse::extract_usage(*value);
  };

  CHECK(usage_of("{\"choices\":[]}").status == UsageStatus::NotPresent);
  CHECK(usage_of("{\"usage\":null}").status == UsageStatus::NotPresent);
  CHECK(usage_of("{\"usage\":{}}").status == UsageStatus::NotPresent);
  CHECK(usage_of("{\"usage\":{\"completion_tokens\":null}}").status == UsageStatus::NotPresent);

  const Usage zero = usage_of("{\"usage\":{\"completion_tokens\":0}}");
  CHECK(zero.status == UsageStatus::ValidTokens);
  CHECK(zero.completion_tokens == 0);
  const Usage value = usage_of("{\"choices\":[],\"usage\":{\"prompt_tokens\":12,"
                               "\"completion_tokens\":42,\"total_tokens\":54}}");
  CHECK(value.status == UsageStatus::ValidTokens);
  CHECK(value.completion_tokens == 42);

  const char* invalid[] = {
      "{\"usage\":\"bad\"}",
      "{\"usage\":[]}",
      "{\"usage\":{\"completion_tokens\":true}}",
      "{\"usage\":{\"completion_tokens\":3.5}}",
      "{\"usage\":{\"completion_tokens\":3.0}}",
      "{\"usage\":{\"completion_tokens\":1e2}}",
      "{\"usage\":{\"completion_tokens\":\"10\"}}",
      "{\"usage\":{\"completion_tokens\":-1}}",
      "{\"usage\":{\"completion_tokens\":99999999999999999999}}",
  };
  for (const char* document : invalid) {
    CHECK(usage_of(document).status == UsageStatus::Invalid);
  }
  CHECK(usage_of("{\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}").status ==
        UsageStatus::NotPresent);
}

void test_sse_max_line_cap_and_reset() {
  infer_bench::sse::Decoder decoder(32);
  CHECK(decoder.feed_each("data: {\"ok\":1}\n", [](std::string_view) {}));
  CHECK(!decoder.overflowed());
  // Unterminated buffer > 32 bytes overflows and clears.
  const std::string oversized(40, 'a');
  CHECK(!decoder.feed_each(oversized, [](std::string_view) {}));
  CHECK(decoder.overflowed());
  CHECK(decoder.buffered_bytes() == 0);
  // Subsequent feeds stay failed until reset().
  CHECK(!decoder.feed_each("data: {\"ok\":2}\n", [](std::string_view) {}));
  decoder.reset();
  CHECK(!decoder.overflowed());
  CHECK(decoder.feed_each("data: {\"ok\":2}\n", [](std::string_view) {}));

  // Single completed line > 32 bytes also overflows.
  const std::string long_line = "data: " + std::string(33, 'x') + "\n";
  CHECK(!decoder.feed_each(long_line, [](std::string_view) {}));
  CHECK(decoder.overflowed());
}

void test_validate_target_url() {
  std::string error;
  CHECK(infer_bench::validate_target_url("http://127.0.0.1:8080", error));
  CHECK(infer_bench::validate_target_url("https://api.example.com/v1", error));
  CHECK(!infer_bench::validate_target_url("file:///etc/passwd", error));
  CHECK(!infer_bench::validate_target_url("ftp://127.0.0.1:21", error));
  CHECK(!infer_bench::validate_target_url("gopher://127.0.0.1:70", error));
  CHECK(!infer_bench::validate_target_url("http://", error));
  CHECK(!infer_bench::validate_target_url("http:///v1", error));
  CHECK(!infer_bench::validate_target_url(" http://127.0.0.1:8080", error));
  CHECK(!infer_bench::validate_target_url("", error));
}

void test_scenario_rejects_nonfinite_and_nul() {
  infer_bench::ScenarioError error;
  CHECK(!infer_bench::parse_scenario("name: bad\ntimeout_s: .nan\n", &error).has_value());
  CHECK(!infer_bench::parse_scenario("name: bad\ntimeout_s: .inf\n", &error).has_value());
  CHECK(!infer_bench::parse_scenario("name: bad\narrival_rate_rps: .nan\n", &error).has_value());
  CHECK(!infer_bench::parse_scenario("name: bad\narrival_rate_rps: .inf\n", &error).has_value());
  CHECK(!infer_bench::parse_scenario(
             "name: bad\nextra_headers:\n  X-Test: \"abc\\u0000def\"\n", &error)
             .has_value());
}

}  // namespace

int main() {
  test_sse_sticky_chunk();
  test_sse_half_line_reassembles();
  test_sse_byte_at_a_time_and_utf8();
  test_sse_ignores_comments_and_foreign_fields();
  test_sse_multiple_frames_in_one_chunk_with_split_boundary();

  test_json_roundtrip_and_escapes();
  test_json_rejects_malformed_documents();
  test_json_duplicate_keys_last_wins();
  test_extract_content_shapes();

  test_shard_plan_partitions_global_concurrency();
  test_concurrent_record_aggregation();

  test_percentile_linear_interpolation();
  test_compute_latency_stats();

  test_error_isolation();
  test_goodput_rps_and_token_rate();

  test_prompt_generation_is_deterministic();
  test_prompt_generation_edge_ratios();

  test_scenario_defaults_and_high_conc();
  test_scenario_rejects_bad_input();
  test_scenario_parses_comments_and_quotes();

  test_report_json_shape();
  test_json_number_formatting();
  test_chat_completions_url_join();

  test_scenario_v3_defaults_and_mapping();
  test_scenario_v3_rejects_bad_input();
  test_generate_warmup_prompts();
  test_extract_usage_validation();
  test_sse_max_line_cap_and_reset();
  test_validate_target_url();
  test_scenario_rejects_nonfinite_and_nul();

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all C++ engine tests passed\n");
  return 0;
}
