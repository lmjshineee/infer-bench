#include "json.hpp"

#include <cstdlib>
#include <cstring>

namespace infer_bench::json {
namespace {

// Recursion guard: a hostile payload such as "[[[[..." must not blow the stack, because
// that is undefined behaviour (and ASan would rightly flag it).
constexpr int kMaxDepth = 64;

void append_utf8(std::string& out, unsigned int code_point) {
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

bool is_digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

const Value* Value::find(std::string_view key) const {
  if (type_ != Type::Object) {
    return nullptr;
  }
  for (auto it = members_.rbegin(); it != members_.rend(); ++it) {
    if (it->first == key) {
      return &it->second;
    }
  }
  return nullptr;
}

class Parser {
 public:
  Parser(std::string_view text, ParseError* error) : text_(text), error_(error) {}

  std::optional<Value> run() {
    skip_whitespace();
    Value value;
    if (!parse_value(value, 0)) {
      record(error_message_);
      return std::nullopt;
    }
    skip_whitespace();
    if (pos_ != text_.size()) {
      return fail("trailing characters after JSON value");
    }
    return value;
  }

 private:
  // Keep the innermost, most specific cause: outer frames return on a nested failure
  // without overwriting the message set by the frame that actually detected it.
  void record(const std::string& message) {
    if (error_ != nullptr && error_->message.empty()) {
      error_->message = message.empty() ? std::string("invalid JSON") : message;
      error_->offset = pos_;
    }
  }

  std::optional<Value> fail(const char* message) {
    record(message);
    return std::nullopt;
  }

  bool eof() const { return pos_ >= text_.size(); }

  char peek() const { return eof() ? '\0' : text_[pos_]; }

  void skip_whitespace() {
    while (!eof()) {
      const char c = text_[pos_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        break;
      }
      ++pos_;
    }
  }

  bool parse_value(Value& out, int depth) {
    if (depth > kMaxDepth) {
      error_message_ = "JSON nesting too deep";
      return false;
    }
    if (eof()) {
      error_message_ = "unexpected end of JSON input";
      return false;
    }
    switch (peek()) {
      case '{':
        return parse_object(out, depth);
      case '[':
        return parse_array(out, depth);
      case '"':
        out.type_ = Type::String;
        return parse_string(out.string_);
      case 't':
        return parse_literal("true", out, Type::Boolean, true);
      case 'f':
        return parse_literal("false", out, Type::Boolean, false);
      case 'n':
        return parse_literal("null", out, Type::Null, false);
      default:
        return parse_number(out);
    }
  }

  bool parse_literal(std::string_view literal, Value& out, Type type, bool boolean) {
    if (text_.compare(pos_, literal.size(), literal) != 0) {
      error_message_ = "invalid JSON literal";
      return false;
    }
    pos_ += literal.size();
    out.type_ = type;
    out.boolean_ = boolean;
    return true;
  }

  bool parse_object(Value& out, int depth) {
    out.type_ = Type::Object;
    ++pos_;  // '{'
    skip_whitespace();
    if (peek() == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_whitespace();
      if (peek() != '"') {
        error_message_ = "expected a string object key";
        return false;
      }
      std::string key;
      if (!parse_string(key)) {
        return false;
      }
      skip_whitespace();
      if (peek() != ':') {
        error_message_ = "expected ':' after object key";
        return false;
      }
      ++pos_;
      skip_whitespace();
      Value member;
      if (!parse_value(member, depth + 1)) {
        return false;
      }
      out.members_.emplace_back(std::move(key), std::move(member));
      skip_whitespace();
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      if (peek() == '}') {
        ++pos_;
        return true;
      }
      error_message_ = "expected ',' or '}' in object";
      return false;
    }
  }

  bool parse_array(Value& out, int depth) {
    out.type_ = Type::Array;
    ++pos_;  // '['
    skip_whitespace();
    if (peek() == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_whitespace();
      Value element;
      if (!parse_value(element, depth + 1)) {
        return false;
      }
      out.elements_.push_back(std::move(element));
      skip_whitespace();
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      if (peek() == ']') {
        ++pos_;
        return true;
      }
      error_message_ = "expected ',' or ']' in array";
      return false;
    }
  }

  bool parse_hex4(unsigned int& out) {
    if (pos_ + 4 > text_.size()) {
      error_message_ = "truncated \\u escape";
      return false;
    }
    out = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_ + static_cast<std::size_t>(i)];
      unsigned int digit = 0;
      if (c >= '0' && c <= '9') {
        digit = static_cast<unsigned int>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<unsigned int>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<unsigned int>(c - 'A' + 10);
      } else {
        error_message_ = "invalid \\u escape";
        return false;
      }
      out = (out << 4) | digit;
    }
    pos_ += 4;
    return true;
  }

  bool parse_string(std::string& out) {
    ++pos_;  // '"'
    out.clear();
    while (true) {
      if (eof()) {
        error_message_ = "unterminated JSON string";
        return false;
      }
      const char c = text_[pos_];
      if (c == '"') {
        ++pos_;
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        error_message_ = "unescaped control character in JSON string";
        return false;
      }
      if (c != '\\') {
        out.push_back(c);
        ++pos_;
        continue;
      }
      ++pos_;
      if (eof()) {
        error_message_ = "unterminated escape sequence";
        return false;
      }
      const char escaped = text_[pos_++];
      switch (escaped) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          unsigned int code_point = 0;
          if (!parse_hex4(code_point)) {
            return false;
          }
          if (code_point >= 0xD800 && code_point <= 0xDBFF) {
            // High surrogate: a low surrogate must follow, else the payload is not valid
            // UTF-16 and the JSON is rejected rather than silently producing mojibake.
            if (text_.compare(pos_, 2, "\\u") != 0) {
              error_message_ = "unpaired high surrogate in \\u escape";
              return false;
            }
            pos_ += 2;
            unsigned int low = 0;
            if (!parse_hex4(low)) {
              return false;
            }
            if (low < 0xDC00 || low > 0xDFFF) {
              error_message_ = "invalid low surrogate in \\u escape";
              return false;
            }
            code_point = 0x10000 + ((code_point - 0xD800) << 10) + (low - 0xDC00);
          } else if (code_point >= 0xDC00 && code_point <= 0xDFFF) {
            error_message_ = "unpaired low surrogate in \\u escape";
            return false;
          }
          append_utf8(out, code_point);
          break;
        }
        default:
          error_message_ = "invalid escape sequence in JSON string";
          return false;
      }
    }
  }

  bool parse_number(Value& out) {
    const std::size_t start = pos_;
    bool is_integer = true;
    if (peek() == '-') {
      ++pos_;
    }
    if (eof() || !is_digit(peek())) {
      error_message_ = "invalid JSON value";
      return false;
    }
    if (peek() == '0') {
      ++pos_;
    } else {
      while (!eof() && is_digit(peek())) {
        ++pos_;
      }
    }
    if (peek() == '.') {
      is_integer = false;
      ++pos_;
      if (eof() || !is_digit(peek())) {
        error_message_ = "invalid number: expected digit after '.'";
        return false;
      }
      while (!eof() && is_digit(peek())) {
        ++pos_;
      }
    }
    if (peek() == 'e' || peek() == 'E') {
      is_integer = false;
      ++pos_;
      if (peek() == '+' || peek() == '-') {
        ++pos_;
      }
      if (eof() || !is_digit(peek())) {
        error_message_ = "invalid number: expected exponent digits";
        return false;
      }
      while (!eof() && is_digit(peek())) {
        ++pos_;
      }
    }
    // The scanned span is already validated as a C-locale floating-point literal, so
    // strtod cannot over-read it (and the process never installs a non-C locale).
    const std::string literal(text_.substr(start, pos_ - start));
    out.type_ = Type::Number;
    out.integer_ = is_integer;
    out.number_ = std::strtod(literal.c_str(), nullptr);
    return true;
  }

  std::string_view text_;
  std::size_t pos_ = 0;
  ParseError* error_ = nullptr;
  std::string error_message_;
};

std::optional<Value> parse(std::string_view text, ParseError* error) {
  if (error != nullptr) {
    error->message.clear();
    error->offset = 0;
  }
  Parser parser(text, error);
  return parser.run();
}

}  // namespace infer_bench::json
