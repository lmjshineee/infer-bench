// Incremental Server-Sent-Events decoding for OpenAI-compatible chat completions.
//
// TCP gives no framing guarantees: one read may carry several `data:` lines, half a line,
// or a comment/heartbeat. The decoder therefore buffers raw bytes and only emits a payload
// once its terminating `\n` has arrived. A trailing line that never got its newline before
// EOF is deliberately *not* emitted: an unterminated frame is a truncated stream, and the
// caller must classify it as such instead of parsing a half-written JSON payload.
//
// Behaviour is identical to `infer_bench.runner.SSEStreamDecoder`.

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"

namespace infer_bench::sse {

// Sentinel payload that terminates a well-formed stream.
inline constexpr std::string_view kDoneSentinel = "[DONE]";

// Hard upper bound for one SSE line (or unterminated buffered prefix) to prevent OOM.
inline constexpr std::size_t kMaxLineBytes = 4 * 1024 * 1024;

class Decoder {
 public:
  explicit Decoder(std::size_t max_line_bytes = kMaxLineBytes)
      : max_line_bytes_(max_line_bytes > 0 ? max_line_bytes : kMaxLineBytes) {}

  // Feed one arbitrary network chunk; return every `data:` payload that is now complete.
  std::vector<std::string> feed(std::string_view chunk);

  // Zero-copy variant used by the runner's hot path: invoke `on_payload` with a view of
  // each complete `data:` payload instead of allocating a vector of strings. Returns false
  // and clears the buffer if any line or buffered prefix exceeds `max_line_bytes_`.
  template <typename OnPayload>
  bool feed_each(std::string_view chunk, OnPayload&& on_payload) {
    if (overflowed_) {
      return false;
    }
    if (chunk.empty()) {
      return true;
    }
    if (chunk.find('\n') == std::string_view::npos &&
        buffer_.size() + chunk.size() > max_line_bytes_) {
      buffer_.clear();
      overflowed_ = true;
      return false;
    }
    buffer_.append(chunk);

    std::size_t consumed = 0;
    while (true) {
      const std::size_t newline = buffer_.find('\n', consumed);
      if (newline == std::string::npos) {
        break;
      }
      if (newline - consumed > max_line_bytes_) {
        buffer_.clear();
        overflowed_ = true;
        return false;
      }
      const std::string_view line(buffer_.data() + consumed, newline - consumed);
      if (const std::optional<std::string_view> payload = data_payload(line)) {
        on_payload(*payload);
      }
      consumed = newline + 1;
    }
    if (consumed > 0) {
      buffer_.erase(0, consumed);
    }
    if (buffer_.size() > max_line_bytes_) {
      buffer_.clear();
      overflowed_ = true;
      return false;
    }
    return true;
  }

  // Bytes held back because their line terminator has not arrived yet.
  std::size_t buffered_bytes() const { return buffer_.size(); }

  bool overflowed() const { return overflowed_; }

  void reset() {
    buffer_.clear();
    overflowed_ = false;
  }

 private:
  // Payload of a `data:` line, or nullopt for blanks/comments/other fields.
  static std::optional<std::string_view> data_payload(std::string_view line);

  std::string buffer_;
  std::size_t max_line_bytes_ = kMaxLineBytes;
  bool overflowed_ = false;
};

// Result of looking for `choices[0].delta.content` in one chunk.
enum class ContentStatus {
  // This frame carries a token: `content` is a non-empty string view into the parsed JSON.
  Token,
  // This frame carries no token (finish frame, empty delta, usage-only frame).
  NoToken,
  // Structurally unexpected payload: the request must be counted as `invalid_payload`.
  ShapeError,
};

struct Content {
  ContentStatus status = ContentStatus::NoToken;
  std::string_view content;

  bool has_token() const { return status == ContentStatus::Token; }
};

// Extract the non-empty `choices[0].delta.content` of one parsed chunk.
//
// Mirrors `infer_bench.runner._extract_content`: missing or `null` containers mean "no
// token", while a container of the wrong JSON type is a shape error. The returned view is
// only valid while the parsed `event` is alive.
Content extract_content(const json::Value& event);

// Result of validating the optional top-level `usage` object of one chunk.
enum class UsageStatus {
  // No `usage` field, `usage: null`, no `usage.completion_tokens`, or null tokens.
  NotPresent,
  // `usage.completion_tokens` is a valid non-negative JSON integer.
  ValidTokens,
  // `usage` is not an object or `completion_tokens` is not a non-negative integer.
  Invalid,
};

struct Usage {
  UsageStatus status = UsageStatus::NotPresent;
  long long completion_tokens = 0;
};

// Validate `usage` / `usage.completion_tokens` of one parsed chunk.
Usage extract_usage(const json::Value& event);

}  // namespace infer_bench::sse
