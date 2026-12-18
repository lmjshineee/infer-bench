// Target URL joining (curl-free, so it is unit-testable without libcurl).

#pragma once

#include <string>

namespace infer_bench {

// Path appended to the target base URL.
inline constexpr const char* kChatCompletionsPath = "/v1/chat/completions";

// Join the target base URL with the chat-completions path the same way the Python runner
// does (`target_url.rstrip("/") + "/v1/chat/completions"`).
std::string chat_completions_url(const std::string& target_url);

// Validate that `target_url` is an absolute http(s) URL with a non-empty host authority
// and no whitespace or control characters.
bool validate_target_url(const std::string& target_url, std::string& error);

}  // namespace infer_bench
