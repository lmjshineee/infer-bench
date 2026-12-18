#include "url.hpp"

#include <cstddef>
#include <string_view>

namespace infer_bench {
namespace {

bool starts_with_ci(std::string_view text, std::string_view prefix) {
  if (text.size() < prefix.size()) {
    return false;
  }
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    char a = text[i];
    char b = prefix[i];
    if (a >= 'A' && a <= 'Z') {
      a = static_cast<char>(a - 'A' + 'a');
    }
    if (b >= 'A' && b <= 'Z') {
      b = static_cast<char>(b - 'A' + 'a');
    }
    if (a != b) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::string chat_completions_url(const std::string& target_url) {
  std::size_t end = target_url.size();
  while (end > 0 && target_url[end - 1] == '/') {
    --end;
  }
  return target_url.substr(0, end) + kChatCompletionsPath;
}

bool validate_target_url(const std::string& target_url, std::string& error) {
  if (target_url.empty()) {
    error = "invalid target URL: must not be empty";
    return false;
  }
  for (unsigned char ch : target_url) {
    if (ch <= 0x20 || ch == 0x7F) {
      error = "invalid target URL: must not contain whitespace or control characters";
      return false;
    }
  }
  std::size_t host_start = 0;
  if (starts_with_ci(target_url, "http://")) {
    host_start = 7;
  } else if (starts_with_ci(target_url, "https://")) {
    host_start = 8;
  } else {
    error = "invalid target URL: unsupported or missing scheme (expected http:// or https://)";
    return false;
  }
  if (host_start >= target_url.size()) {
    error = "invalid target URL: missing host";
    return false;
  }
  const std::size_t authority_end = target_url.find_first_of("/?#", host_start);
  const std::string_view authority =
      authority_end == std::string::npos
          ? std::string_view(target_url).substr(host_start)
          : std::string_view(target_url).substr(host_start, authority_end - host_start);
  if (authority.empty()) {
    error = "invalid target URL: missing host";
    return false;
  }
  return true;
}

}  // namespace infer_bench
