#include "url.hpp"

#include <cstddef>

namespace infer_bench {

std::string chat_completions_url(const std::string& target_url) {
  std::size_t end = target_url.size();
  while (end > 0 && target_url[end - 1] == '/') {
    --end;
  }
  return target_url.substr(0, end) + kChatCompletionsPath;
}

}  // namespace infer_bench
