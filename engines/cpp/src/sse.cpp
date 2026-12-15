#include "sse.hpp"

#include <optional>
#include <utility>

namespace infer_bench::sse {
namespace {

constexpr std::string_view kDataField = "data";

bool is_space(char c) {
  // The ASCII whitespace set Python's `bytes.strip()` removes.
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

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

}  // namespace

// Parse one `\n`-terminated SSE line, returning the payload of its `data:` field.
// Blank separator lines, `:` comment lines and every other field type are ignored.
std::optional<std::string_view> Decoder::data_payload(std::string_view line) {
  if (!line.empty() && line.back() == '\r') {
    line.remove_suffix(1);
  }
  if (line.empty() || line.front() == ':') {
    return std::nullopt;
  }
  const std::size_t separator = line.find(':');
  if (separator == std::string_view::npos) {
    return std::nullopt;
  }
  if (trim(line.substr(0, separator)) != kDataField) {
    return std::nullopt;
  }
  const std::string_view payload = trim(line.substr(separator + 1));
  if (payload.empty()) {
    return std::nullopt;
  }
  return payload;
}

std::vector<std::string> Decoder::feed(std::string_view chunk) {
  std::vector<std::string> payloads;
  feed_each(chunk, [&payloads](std::string_view payload) { payloads.emplace_back(payload); });
  return payloads;
}

Content extract_content(const json::Value& event) {
  Content result;
  if (!event.is_object()) {
    result.status = ContentStatus::ShapeError;
    return result;
  }
  const json::Value* choices = event.find("choices");
  if (choices == nullptr || choices->is_null()) {
    return result;
  }
  if (!choices->is_array()) {
    result.status = ContentStatus::ShapeError;
    return result;
  }
  if (choices->size() == 0) {
    return result;
  }
  const json::Value& first = choices->at(0);
  if (!first.is_object()) {
    result.status = ContentStatus::ShapeError;
    return result;
  }
  const json::Value* delta = first.find("delta");
  if (delta == nullptr || delta->is_null()) {
    return result;
  }
  if (!delta->is_object()) {
    result.status = ContentStatus::ShapeError;
    return result;
  }
  const json::Value* content = delta->find("content");
  if (content == nullptr || content->is_null()) {
    return result;
  }
  if (!content->is_string()) {
    result.status = ContentStatus::ShapeError;
    return result;
  }
  if (content->as_string().empty()) {
    return result;
  }
  result.status = ContentStatus::Token;
  result.content = content->as_string();
  return result;
}

Usage extract_usage(const json::Value& event) {
  Usage result;
  if (!event.is_object()) {
    result.status = UsageStatus::Invalid;
    return result;
  }
  const json::Value* usage = event.find("usage");
  if (usage == nullptr || usage->is_null()) {
    return result;
  }
  if (!usage->is_object()) {
    result.status = UsageStatus::Invalid;
    return result;
  }
  const json::Value* tokens = usage->find("completion_tokens");
  if (tokens == nullptr || tokens->is_null()) {
    return result;
  }
  if (!tokens->is_integer()) {
    result.status = UsageStatus::Invalid;
    return result;
  }
  const double value = tokens->as_number();
  // 2^53 - 1 is the largest integer exactly representable in a JSON double.
  constexpr double kMaxExactInteger = 9007199254740991.0;
  if (!(value >= 0.0) || value > kMaxExactInteger) {
    result.status = UsageStatus::Invalid;
    return result;
  }
  result.status = UsageStatus::ValidTokens;
  result.completion_tokens = static_cast<long long>(value);
  return result;
}

}  // namespace infer_bench::sse
