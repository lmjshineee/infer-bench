// Scenario YAML loading/validation and deterministic prompt generation.
//
// The accepted surface is exactly `ScenarioConfig` from `src/infer_bench/schemas.py`: a
// flat YAML mapping of scalars. Nested structures are rejected instead of silently
// producing wrong numbers, and unknown keys fail loudly so typos cannot be ignored.
//
// Prompts are deterministic per `seed` and satisfy the shared-prefix contract: the first
// `ceil(num_requests * shared_prefix_ratio)` prompts start with one identical block of at
// least `kMinSharedPrefixChars` (64) characters, so a prefix-cache mock (default
// `prefix_len = 64`) really hits on it. Remaining prompts start with an index-tagged,
// therefore collision-free, unique prefix.

#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infer_bench {

// The shared block is always at least this long so a mock with `prefix_len = 64` can hit.
inline constexpr std::size_t kMinSharedPrefixChars = 64;

// Mirrors `ScenarioConfig` in `src/infer_bench/schemas.py`.
struct ScenarioConfig {
  std::string name;
  std::string model = "mock-llm";
  long long num_requests = 10;
  long long max_concurrency = 4;
  std::optional<double> arrival_rate_rps;
  long long prompt_chars = 128;
  double shared_prefix_ratio = 0.0;
  long long max_tokens = 8;
  double timeout_s = 10.0;
  long long seed = 42;
  long long warmup_requests = 0;
  bool include_usage = false;
  std::map<std::string, std::string> extra_headers;
};

struct ScenarioError {
  std::string message;
};

// Parse and validate scenario YAML text. On failure `error->message` explains why.
std::optional<ScenarioConfig> parse_scenario(std::string_view yaml, ScenarioError* error);

// Read, parse and validate a scenario YAML file.
std::optional<ScenarioConfig> load_scenario(const std::string& path, ScenarioError* error);

// Build `scenario.num_requests` prompts deterministically from `scenario.seed`.
std::vector<std::string> generate_prompts(const ScenarioConfig& scenario);

// Build `scenario.warmup_requests` deterministic warmup prompts from an independent seed.
// Never perturbs `generate_prompts`.
std::vector<std::string> generate_warmup_prompts(const ScenarioConfig& scenario);

}  // namespace infer_bench
