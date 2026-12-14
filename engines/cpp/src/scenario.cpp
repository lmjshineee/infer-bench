#include "scenario.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <utility>

namespace infer_bench {
namespace {

constexpr std::string_view kPromptAlphabet = "abcdefghijklmnopqrstuvwxyz0123456789";

// ------------------------------------------------------------------ YAML scalars

enum class ScalarKind { Null, Bool, Number, String };

struct Scalar {
  ScalarKind kind = ScalarKind::Null;
  bool boolean = false;
  bool is_integer = false;
  long long integer = 0;
  double number = 0.0;
  std::string text;
};

bool is_space(char c) { return c == ' ' || c == '\t'; }

std::string_view trim(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end && is_space(text[begin])) {
    ++begin;
  }
  while (end > begin && is_space(text[end - 1])) {
    --end;
  }
  return text.substr(begin, end - begin);
}

std::string to_lower(std::string_view text) {
  std::string lowered(text);
  for (char& c : lowered) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return lowered;
}

bool parse_integer(std::string_view text, long long& out) {
  if (text.empty()) {
    return false;
  }
  if (text.front() == '+') {
    text.remove_prefix(1);
  }
  if (text.empty()) {
    return false;
  }
  long long value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc() || result.ptr != text.data() + text.size()) {
    return false;
  }
  out = value;
  return true;
}

// Strict decimal-float grammar: [+-]? ( digits [ '.' digits? ] | '.' digits ) [ e[+-]digits ]
bool is_decimal_float(std::string_view text) {
  std::size_t i = 0;
  const std::size_t n = text.size();
  if (i < n && (text[i] == '+' || text[i] == '-')) {
    ++i;
  }
  std::size_t int_digits = 0;
  while (i < n && text[i] >= '0' && text[i] <= '9') {
    ++i;
    ++int_digits;
  }
  std::size_t frac_digits = 0;
  if (i < n && text[i] == '.') {
    ++i;
    while (i < n && text[i] >= '0' && text[i] <= '9') {
      ++i;
      ++frac_digits;
    }
  }
  if (int_digits == 0 && frac_digits == 0) {
    return false;
  }
  if (i < n && (text[i] == 'e' || text[i] == 'E')) {
    ++i;
    if (i < n && (text[i] == '+' || text[i] == '-')) {
      ++i;
    }
    std::size_t exp_digits = 0;
    while (i < n && text[i] >= '0' && text[i] <= '9') {
      ++i;
      ++exp_digits;
    }
    if (exp_digits == 0) {
      return false;
    }
  }
  return i == n;
}

bool parse_float(std::string_view text, double& out) {
  if (!is_decimal_float(text)) {
    return false;
  }
  // Validated above, so strtod consumes exactly the span. The process never installs a
  // non-C locale, thus '.' is always the decimal separator.
  const std::string literal(text);
  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(literal.c_str(), &end);
  if (end != literal.c_str() + literal.size()) {
    return false;
  }
  if (!std::isfinite(value)) {
    // A non-finite timeout/ratio cannot be reported as JSON and has no defined meaning.
    return false;
  }
  out = value;
  return true;
}

void append_utf8(std::string& out, unsigned long code_point) {
  if (code_point < 0x80) {
    out.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else if (code_point < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
}

bool read_hex(std::string_view text, std::size_t begin, std::size_t count, unsigned long& out) {
  if (begin + count > text.size()) {
    return false;
  }
  out = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const char c = text[begin + i];
    unsigned long digit = 0;
    if (c >= '0' && c <= '9') {
      digit = static_cast<unsigned long>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      digit = static_cast<unsigned long>(c - 'a' + 10);
    } else if (c >= 'A' && c <= 'F') {
      digit = static_cast<unsigned long>(c - 'A' + 10);
    } else {
      return false;
    }
    out = (out << 4) | digit;
  }
  return true;
}

// Leading-emitter: consumes `*cursor` and appends the decoded text, updating the cursor.
bool parse_quoted(std::string_view raw, std::size_t& cursor, std::string& out, std::string& error) {
  const char quote = raw[cursor];
  ++cursor;
  while (true) {
    if (cursor >= raw.size()) {
      error = "unterminated quoted scalar";
      return false;
    }
    const char c = raw[cursor];
    if (c == quote) {
      if (quote == '\'') {
        // In single-quoted YAML a doubled quote is an escaped quote.
        if (cursor + 1 < raw.size() && raw[cursor + 1] == '\'') {
          out.push_back('\'');
          cursor += 2;
          continue;
        }
      }
      ++cursor;
      return true;
    }
    if (quote == '\'' || c != '\\') {
      out.push_back(c);
      ++cursor;
      continue;
    }
    ++cursor;
    if (cursor >= raw.size()) {
      error = "unterminated escape sequence";
      return false;
    }
    const char escaped = raw[cursor++];
    switch (escaped) {
      case '"':
      case '\\':
      case '/':
        out.push_back(escaped);
        break;
      case 'n':
        out.push_back('\n');
        break;
      case 't':
        out.push_back('\t');
        break;
      case 'r':
        out.push_back('\r');
        break;
      case '0':
        out.push_back('\0');
        break;
      case 'a':
        out.push_back('\a');
        break;
      case 'b':
        out.push_back('\b');
        break;
      case 'f':
        out.push_back('\f');
        break;
      case 'v':
        out.push_back('\v');
        break;
      case 'e':
        out.push_back('\x1b');
        break;
      case 'x':
      case 'u':
      case 'U': {
        const std::size_t count = escaped == 'x' ? 2 : (escaped == 'u' ? 4 : 8);
        unsigned long code_point = 0;
        if (!read_hex(raw, cursor, count, code_point) || code_point > 0x10FFFF) {
          error = "invalid unicode escape in quoted scalar";
          return false;
        }
        cursor += count;
        append_utf8(out, code_point);
        break;
      }
      default:
        error = "invalid escape sequence in quoted scalar";
        return false;
    }
  }
}

// Parse one YAML scalar (the text after `key:`). Never throws.
std::optional<Scalar> parse_scalar(std::string_view raw, std::string& error) {
  raw = trim(raw);
  Scalar scalar;
  if (raw.empty()) {
    return scalar;  // Null
  }
  if (raw.front() == '"' || raw.front() == '\'') {
    std::size_t cursor = 0;
    std::string text;
    if (!parse_quoted(raw, cursor, text, error)) {
      return std::nullopt;
    }
    const std::string_view rest = trim(raw.substr(cursor));
    if (!rest.empty() && rest.front() != '#') {
      error = "unexpected trailing characters after quoted scalar";
      return std::nullopt;
    }
    scalar.kind = ScalarKind::String;
    scalar.text = std::move(text);
    return scalar;
  }

  // Bare scalar: a '#' that starts a token begins a comment.
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '#' && (i == 0 || is_space(raw[i - 1]))) {
      raw = trim(raw.substr(0, i));
      break;
    }
  }
  if (raw.empty()) {
    return scalar;  // Null
  }

  const std::string lowered = to_lower(raw);
  if (lowered == "null" || lowered == "~") {
    return scalar;  // Null
  }
  if (lowered == "true" || lowered == "yes" || lowered == "on") {
    scalar.kind = ScalarKind::Bool;
    scalar.boolean = true;
    return scalar;
  }
  if (lowered == "false" || lowered == "no" || lowered == "off") {
    scalar.kind = ScalarKind::Bool;
    scalar.boolean = false;
    return scalar;
  }
  long long integer = 0;
  if (parse_integer(raw, integer)) {
    scalar.kind = ScalarKind::Number;
    scalar.is_integer = true;
    scalar.integer = integer;
    scalar.number = static_cast<double>(integer);
    return scalar;
  }
  double number = 0.0;
  if (parse_float(raw, number)) {
    scalar.kind = ScalarKind::Number;
    scalar.is_integer = false;
    scalar.number = number;
    return scalar;
  }
  scalar.kind = ScalarKind::String;
  scalar.text = std::string(raw);
  return scalar;
}

// ------------------------------------------------------------------ YAML mapping

using YamlMapping = std::map<std::string, Scalar>;

bool parse_yaml_mapping(std::string_view text, YamlMapping& out, std::string& error) {
  std::size_t line_number = 0;
  std::size_t cursor = 0;
  while (cursor <= text.size()) {
    std::size_t newline = text.find('\n', cursor);
    if (newline == std::string_view::npos) {
      newline = text.size();
    }
    std::string_view line = text.substr(cursor, newline - cursor);
    cursor = newline + 1;
    ++line_number;
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    const std::string_view stripped = trim(line);
    if (stripped.empty() || stripped.front() == '#') {
      continue;
    }
    if (stripped == "---" || stripped == "...") {
      continue;  // optional document marker
    }
    if (is_space(line.front())) {
      error = "scenario file must be a flat YAML mapping (line " +
              std::to_string(line_number) + " is indented)";
      return false;
    }
    if (stripped.front() == '-') {
      error = "scenario file must contain a YAML mapping, not a sequence";
      return false;
    }
    // Key/value separator: the first ':' that is followed by a space or end-of-line.
    std::size_t separator = std::string_view::npos;
    for (std::size_t i = 0; i < line.size(); ++i) {
      if (line[i] != ':') {
        continue;
      }
      if (i + 1 == line.size() || is_space(line[i + 1])) {
        separator = i;
        break;
      }
    }
    if (separator == std::string_view::npos) {
      error = "line " + std::to_string(line_number) +
              " is not a 'key: value' pair: " + std::string(stripped);
      return false;
    }
    const std::string_view key = trim(line.substr(0, separator));
    if (key.empty()) {
      error = "line " + std::to_string(line_number) + " has an empty key";
      return false;
    }
    auto scalar = parse_scalar(line.substr(separator + 1), error);
    if (!scalar.has_value()) {
      error = "line " + std::to_string(line_number) + ": " + error;
      return false;
    }
    out[std::string(key)] = std::move(*scalar);
  }
  if (out.empty()) {
    error = "scenario file must contain a YAML mapping";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------ typed field access

bool unknown_fields(const YamlMapping& mapping, std::string& error) {
  static constexpr const char* kKnown[] = {
      "name",          "model",     "num_requests",       "max_concurrency",
      "arrival_rate_rps", "prompt_chars", "shared_prefix_ratio", "max_tokens",
      "timeout_s",     "seed",
  };
  std::string unknowns;
  for (const auto& entry : mapping) {
    const std::string& key = entry.first;
    bool known = false;
    for (const char* candidate : kKnown) {
      if (key == candidate) {
        known = true;
        break;
      }
    }
    if (!known) {
      if (!unknowns.empty()) {
        unknowns += ", ";
      }
      unknowns += key;
    }
  }
  if (!unknowns.empty()) {
    error = "scenario file has unknown field(s): " + unknowns;
    return true;
  }
  return false;
}

bool as_int(const std::string& key, const Scalar& scalar, long long& out, std::string& error) {
  if (scalar.kind != ScalarKind::Number || !scalar.is_integer) {
    error = "scenario field '" + key + "' must be an integer";
    return false;
  }
  out = scalar.integer;
  return true;
}

bool as_float(const std::string& key, const Scalar& scalar, double& out, std::string& error) {
  if (scalar.kind != ScalarKind::Number) {
    error = "scenario field '" + key + "' must be a number";
    return false;
  }
  out = scalar.number;
  return true;
}

bool as_string(const std::string& key, const Scalar& scalar, std::string& out, std::string& error) {
  if (scalar.kind != ScalarKind::String || trim(scalar.text).empty()) {
    error = "scenario field '" + key + "' must be a non-empty string";
    return false;
  }
  out = scalar.text;
  return true;
}

bool optional_int(const YamlMapping& mapping, const std::string& key, long long& out,
                  std::string& error) {
  const auto it = mapping.find(key);
  return it == mapping.end() || as_int(key, it->second, out, error);
}

bool optional_float(const YamlMapping& mapping, const std::string& key, double& out,
                    std::string& error) {
  const auto it = mapping.find(key);
  return it == mapping.end() || as_float(key, it->second, out, error);
}

bool validate(const ScenarioConfig& scenario, std::string& error) {
  if (scenario.num_requests <= 0) {
    error = "num_requests must be > 0, got " + std::to_string(scenario.num_requests);
    return false;
  }
  if (scenario.max_concurrency <= 0) {
    error = "max_concurrency must be > 0, got " + std::to_string(scenario.max_concurrency);
    return false;
  }
  if (!(scenario.shared_prefix_ratio >= 0.0 && scenario.shared_prefix_ratio <= 1.0)) {
    error = "shared_prefix_ratio must be within [0.0, 1.0], got " +
            std::to_string(scenario.shared_prefix_ratio);
    return false;
  }
  if (scenario.prompt_chars <= 0) {
    error = "prompt_chars must be > 0, got " + std::to_string(scenario.prompt_chars);
    return false;
  }
  if (scenario.max_tokens <= 0) {
    error = "max_tokens must be > 0, got " + std::to_string(scenario.max_tokens);
    return false;
  }
  if (!(scenario.timeout_s > 0.0)) {
    error = "timeout_s must be > 0, got " + std::to_string(scenario.timeout_s);
    return false;
  }
  if (scenario.arrival_rate_rps.has_value() && !(*scenario.arrival_rate_rps > 0.0)) {
    error = "arrival_rate_rps must be > 0 when set, got " +
            std::to_string(*scenario.arrival_rate_rps);
    return false;
  }
  return true;
}

}  // namespace

std::optional<ScenarioConfig> parse_scenario(std::string_view yaml, ScenarioError* error) {
  ScenarioError local;
  ScenarioError& sink = error != nullptr ? *error : local;
  YamlMapping mapping;
  std::string message;
  if (!parse_yaml_mapping(yaml, mapping, message)) {
    sink.message = message;
    return std::nullopt;
  }
  if (unknown_fields(mapping, message)) {
    sink.message = message;
    return std::nullopt;
  }
  const auto name_it = mapping.find("name");
  if (name_it == mapping.end()) {
    sink.message = "scenario file is missing required field 'name'";
    return std::nullopt;
  }

  ScenarioConfig scenario;
  if (!as_string("name", name_it->second, scenario.name, message)) {
    sink.message = message;
    return std::nullopt;
  }
  if (const auto it = mapping.find("model"); it != mapping.end()) {
    if (!as_string("model", it->second, scenario.model, message)) {
      sink.message = message;
      return std::nullopt;
    }
  }
  const auto rate_it = mapping.find("arrival_rate_rps");
  if (rate_it != mapping.end() && rate_it->second.kind != ScalarKind::Null) {
    double rate = 0.0;
    if (!as_float("arrival_rate_rps", rate_it->second, rate, message)) {
      sink.message = message;
      return std::nullopt;
    }
    scenario.arrival_rate_rps = rate;
  }
  if (!optional_int(mapping, "num_requests", scenario.num_requests, message) ||
      !optional_int(mapping, "max_concurrency", scenario.max_concurrency, message) ||
      !optional_int(mapping, "prompt_chars", scenario.prompt_chars, message) ||
      !optional_int(mapping, "max_tokens", scenario.max_tokens, message) ||
      !optional_int(mapping, "seed", scenario.seed, message) ||
      !optional_float(mapping, "shared_prefix_ratio", scenario.shared_prefix_ratio, message) ||
      !optional_float(mapping, "timeout_s", scenario.timeout_s, message)) {
    sink.message = message;
    return std::nullopt;
  }
  if (!validate(scenario, message)) {
    sink.message = message;
    return std::nullopt;
  }
  return scenario;
}

std::optional<ScenarioConfig> load_scenario(const std::string& path, ScenarioError* error) {
  ScenarioError local;
  ScenarioError& sink = error != nullptr ? *error : local;

  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    sink.message = "cannot read scenario " + path + ": " + std::strerror(errno);
    return std::nullopt;
  }
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  if (stream.bad()) {
    sink.message = "cannot read scenario " + path + ": " + std::strerror(errno);
    return std::nullopt;
  }
  const std::string text = buffer.str();

  ScenarioError parse_error;
  auto scenario = parse_scenario(text, &parse_error);
  if (!scenario.has_value()) {
    sink.message = "invalid scenario " + path + ": " + parse_error.message;
    return std::nullopt;
  }
  return scenario;
}

// ------------------------------------------------------------------ prompts

namespace {

// Deterministic SplitMix64: stable across platforms and builds, and fast enough that
// prompt generation never distorts a benchmark.
class SplitMix64 {
 public:
  explicit SplitMix64(unsigned long long seed) : state_(seed) {}

  unsigned long long next() {
    state_ += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  // Uniform index in `0..bound` via rejection sampling: accepting only values below the
  // largest multiple of `bound` keeps the distribution unbiased without 128-bit math.
  std::size_t below(std::size_t bound) {
    if (bound == 0) {
      return 0;
    }
    const unsigned long long bound64 = static_cast<unsigned long long>(bound);
    const unsigned long long limit = ~0ULL - (~0ULL % bound64);
    while (true) {
      const unsigned long long value = next();
      if (value < limit) {
        return static_cast<std::size_t>(value % bound64);
      }
    }
  }

 private:
  unsigned long long state_;
};

}  // namespace

std::vector<std::string> generate_prompts(const ScenarioConfig& scenario) {
  const std::size_t total_chars = static_cast<std::size_t>(
      std::max<long long>(scenario.prompt_chars, static_cast<long long>(kMinSharedPrefixChars)));
  const std::size_t prefix_len = std::max<std::size_t>(total_chars / 2, kMinSharedPrefixChars);
  const std::size_t tail_len = total_chars - prefix_len;

  const double requested_shared = std::ceil(
      static_cast<double>(scenario.num_requests) * scenario.shared_prefix_ratio);
  std::size_t shared_count = 0;
  if (requested_shared > 0.0) {
    shared_count = std::min<std::size_t>(
        static_cast<std::size_t>(requested_shared),
        static_cast<std::size_t>(scenario.num_requests));
  }

  SplitMix64 rng(static_cast<unsigned long long>(scenario.seed));
  auto random_text = [&rng](std::size_t length) {
    std::string text;
    text.reserve(length);
    for (std::size_t i = 0; i < length; ++i) {
      text.push_back(kPromptAlphabet[rng.below(kPromptAlphabet.size())]);
    }
    return text;
  };

  const std::string shared_prefix = random_text(prefix_len);
  std::vector<std::string> prompts;
  prompts.reserve(static_cast<std::size_t>(scenario.num_requests));
  for (long long index = 0; index < scenario.num_requests; ++index) {
    std::string prompt;
    prompt.reserve(total_chars);
    if (static_cast<std::size_t>(index) < shared_count) {
      prompt += shared_prefix;
    } else {
      char tag_buffer[32];
      std::snprintf(tag_buffer, sizeof(tag_buffer), "u%06lld-",
                    static_cast<long long>(index));
      const std::size_t tag_len = std::strlen(tag_buffer);
      prompt += tag_buffer;
      if (prefix_len > tag_len) {
        prompt += random_text(prefix_len - tag_len);
      }
    }
    prompt += random_text(tail_len);
    prompts.push_back(std::move(prompt));
  }
  return prompts;
}

}  // namespace infer_bench
