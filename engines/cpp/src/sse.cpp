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

// Parse one `\n`-terminated SSE line, returning the payload of its `data:` field.
// Blank separator lines, `:` comment lines and every other field type are ignored.
std::optional<std::string> parse_line(std::string_view line) {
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
  return std::string(payload);
}

}  // namespace

std::vector<std::string> Decoder::feed(std::string_view chunk) {
  std::vector<std::string> payloads;
  if (chunk.empty()) {
    return payloads;
  }
  buffer_.append(chunk);

  std::size_t consumed = 0;
  while (true) {
    const std::size_t newline = buffer_.find('\n', consumed);
    if (newline == std::string::npos) {
      break;
    }
    if (auto payload = parse_line(
            std::string_view(buffer_).substr(consumed, newline - consumed))) {
      payloads.push_back(std::move(*payload));
    }
    consumed = newline + 1;
  }
  if (consumed > 0) {
    buffer_.erase(0, consumed);
  }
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

}  // namespace infer_bench::sse
