#include "report.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace infer_bench {

void append_json_string(std::string& out, const std::string& text) {
  out.push_back('"');
  for (const char raw : text) {
    const auto byte = static_cast<unsigned char>(raw);
    switch (byte) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      default:
        if (byte < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(byte));
          out += buffer;
        } else {
          out.push_back(raw);
        }
        break;
    }
  }
  out.push_back('"');
}

std::string format_json_string(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 2);
  append_json_string(out, text);
  return out;
}

namespace {

void append_latency_stats(std::string& out, const LatencyStats& stats, const char* indent) {
  const std::string inner = std::string(indent) + "  ";
  out += "{\n";
  out += inner + "\"count\": " + std::to_string(stats.count) + ",\n";
  out += inner + "\"mean\": " + format_json_number(stats.mean) + ",\n";
  out += inner + "\"p50\": " + format_json_number(stats.p50) + ",\n";
  out += inner + "\"p95\": " + format_json_number(stats.p95) + ",\n";
  out += inner + "\"p99\": " + format_json_number(stats.p99) + ",\n";
  out += inner + "\"min\": " + format_json_number(stats.min) + ",\n";
  out += inner + "\"max\": " + format_json_number(stats.max) + "\n";
  out += indent;
  out += "}";
}

void append_errors(std::string& out, const std::map<std::string, std::int64_t>& errors,
                   const char* indent) {
  if (errors.empty()) {
    out += "{}";
    return;
  }
  const std::string inner = std::string(indent) + "  ";
  out += "{\n";
  bool first = true;
  for (const auto& [error_type, count] : errors) {
    if (!first) {
      out += ",\n";
    }
    first = false;
    out += inner;
    append_json_string(out, error_type);
    out += ": " + std::to_string(count);
  }
  out += "\n";
  out += indent;
  out += "}";
}

}  // namespace

std::string format_json_number(double value) {
  if (!std::isfinite(value)) {
    return "null";
  }
  char buffer[40];
  for (int precision = 15; precision <= 17; ++precision) {
    std::snprintf(buffer, sizeof(buffer), "%.*g", precision, value);
    if (std::strtod(buffer, nullptr) == value) {
      return std::string(buffer);
    }
  }
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return std::string(buffer);
}

std::string render_report_json(const BenchmarkReport& report) {
  std::string out;
  out.reserve(1024);
  out += "{\n";
  out += "  \"scenario\": ";
  append_json_string(out, report.scenario);
  out += ",\n  \"target_url\": ";
  append_json_string(out, report.target_url);
  out += ",\n  \"total_requests\": " + std::to_string(report.total_requests);
  out += ",\n  \"completed_requests\": " + std::to_string(report.completed_requests);
  out += ",\n  \"failed_requests\": " + std::to_string(report.failed_requests);
  out += ",\n  \"error_rate\": " + format_json_number(report.error_rate);
  out += ",\n  \"duration_s\": " + format_json_number(report.duration_s);
  out += ",\n  \"rps\": " + format_json_number(report.rps);
  out += ",\n  \"output_tokens_per_sec\": " + format_json_number(report.output_tokens_per_sec);

  const auto append_optional = [&out](const char* key, const std::optional<LatencyStats>& stats) {
    out += ",\n  \"";
    out += key;
    out += "\": ";
    if (stats.has_value()) {
      append_latency_stats(out, *stats, "  ");
    } else {
      out += "null";
    }
  };
  append_optional("ttft_ms", report.ttft_ms);
  append_optional("itl_ms", report.itl_ms);
  append_optional("e2e_ms", report.e2e_ms);

  out += ",\n  \"errors\": ";
  append_errors(out, report.errors, "  ");
  out += "\n}\n";
  return out;
}

}  // namespace infer_bench
