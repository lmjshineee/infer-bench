// Minimal, dependency-free JSON reader for OpenAI `chat.completion.chunk` payloads.
//
// The engine only ever parses small SSE payloads, so a compact recursive-descent parser
// is enough. It is strict where it matters for the error taxonomy: anything that is not
// well-formed RFC 8259 JSON is reported as a parse failure (-> `invalid_json`), which is a
// different bucket from "valid JSON but not a chunk-shaped object" (`invalid_payload`).
//
// Object members keep their document order; duplicate keys resolve last-wins, matching
// Python's `json.loads`.

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infer_bench::json {

enum class Type { Null, Boolean, Number, String, Array, Object };

class Value {
 public:
  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_object() const { return type_ == Type::Object; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_string() const { return type_ == Type::String; }
  bool is_number() const { return type_ == Type::Number; }
  // True for a JSON number written without a fraction or exponent (Python `int`).
  bool is_integer() const { return type_ == Type::Number && integer_; }

  bool as_bool() const { return boolean_; }
  double as_number() const { return number_; }
  const std::string& as_string() const { return string_; }

  // Array access; `at()` must only be called for `is_array()` values.
  std::size_t size() const { return type_ == Type::Object ? members_.size() : elements_.size(); }
  const Value& at(std::size_t index) const { return elements_[index]; }

  // Object lookup; last duplicate wins (Python dict semantics). Returns nullptr if absent.
  const Value* find(std::string_view key) const;

 private:
  friend class Parser;

  Type type_ = Type::Null;
  bool boolean_ = false;
  double number_ = 0.0;
  bool integer_ = false;
  std::string string_;
  std::vector<Value> elements_;
  std::vector<std::pair<std::string, Value>> members_;
};

struct ParseError {
  std::string message;
  std::size_t offset = 0;
};

// Parse a complete JSON document. Returns `std::nullopt` (and fills `error` when given)
// for malformed input, including trailing garbage after the top-level value.
std::optional<Value> parse(std::string_view text, ParseError* error = nullptr);

}  // namespace infer_bench::json
