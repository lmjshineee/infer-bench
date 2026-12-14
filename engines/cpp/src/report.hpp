// JSON report serialisation, byte-compatible with `BenchmarkReport` in
// `src/infer_bench/schemas.py`.
//
// `BenchmarkReport.from_dict(...)` must be able to consume this document unmodified, so
// the field names, order, nullability and numeric types are part of the shared contract.

#pragma once

#include <string>

#include "metrics.hpp"

namespace infer_bench {

// Shortest representation that round-trips to the same double; `null` for non-finite
// values, which JSON (and the Python contract) cannot represent.
std::string format_json_number(double value);

// Append / build a JSON string literal (quotes and escapes included).
void append_json_string(std::string& out, const std::string& text);
std::string format_json_string(const std::string& text);

// Pretty-printed (2-space indent) report plus a trailing newline, exactly like the Python
// CLI's `json.dumps(report.to_dict(), indent=2) + "\n"`.
std::string render_report_json(const BenchmarkReport& report);

}  // namespace infer_bench
