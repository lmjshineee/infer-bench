// Target URL joining (curl-free, so it is unit-testable without libcurl).

#pragma once

#include <string>

namespace infer_bench {

// Path appended to the target base URL.
inline constexpr const char* kChatCompletionsPath = "/v1/chat/completions";

// Join the target base URL with the chat-completions path the same way the Python runner
// does (`target_url.rstrip("/") + "/v1/chat/completions"`).
std::string chat_completions_url(const std::string& target_url);

}  // namespace infer_bench
