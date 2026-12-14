#include "cli.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "metrics.hpp"
#include "report.hpp"
#include "runner.hpp"
#include "scenario.hpp"

namespace infer_bench {
namespace {

constexpr int kExitOk = 0;
constexpr int kExitRuntimeError = 1;

constexpr std::string_view kUsage =
    "USAGE:\n"
    "    infer-bench-cpp run --scenario <path.yaml> --target <base_url> --out <report.json>"
    " [--api-key <key>]\n"
    "\n"
    "OPTIONS:\n"
    "    --scenario <path>   scenario YAML (ScenarioConfig fields)\n"
    "    --target <url>      base URL of the OpenAI-compatible server\n"
    "    --out <path>        path of the JSON BenchmarkReport to write\n"
    "    --api-key <key>     optional bearer token\n"
    "    -h, --help          print this help\n";

struct RunArgs {
  std::string scenario;
  std::string target;
  std::string out;
  std::string api_key;
};

struct ParseOutcome {
  bool ok = false;
  bool help = false;
  RunArgs args;
  std::string error;
};

bool take_value(const std::vector<std::string>& argv, std::size_t& index, std::string& out,
                std::string& error) {
  if (index >= argv.size()) {
    error = "argument '" + argv[index - 1] + "' needs a value";
    return false;
  }
  out = argv[index];
  ++index;
  if (out.empty()) {
    error = "argument '" + argv[index - 2] + "' must not be empty";
    return false;
  }
  return true;
}

ParseOutcome parse_args(const std::vector<std::string>& argv) {
  ParseOutcome outcome;
  if (argv.empty()) {
    outcome.error = "missing subcommand, expected 'run'";
    return outcome;
  }
  if (argv[0] == "-h" || argv[0] == "--help" || argv[0] == "help") {
    outcome.ok = true;
    outcome.help = true;
    return outcome;
  }
  if (argv[0] != "run") {
    outcome.error = "unknown subcommand '" + argv[0] + "', expected 'run'";
    return outcome;
  }

  std::optional<std::string> scenario;
  std::optional<std::string> target;
  std::optional<std::string> out;
  std::optional<std::string> api_key;

  std::size_t index = 1;
  while (index < argv.size()) {
    const std::string raw = argv[index];
    ++index;
    if (raw == "-h" || raw == "--help") {
      outcome.ok = true;
      outcome.help = true;
      return outcome;
    }

    std::string flag = raw;
    std::optional<std::string> inline_value;
    const std::size_t equals = raw.find('=');
    if (raw.rfind("--", 0) == 0 && equals != std::string::npos) {
      flag = raw.substr(0, equals);
      inline_value = raw.substr(equals + 1);
    }

    std::optional<std::string>* slot = nullptr;
    if (flag == "--scenario") {
      slot = &scenario;
    } else if (flag == "--target") {
      slot = &target;
    } else if (flag == "--out") {
      slot = &out;
    } else if (flag == "--api-key") {
      slot = &api_key;
    } else {
      outcome.error = "unrecognized argument '" + raw + "'";
      return outcome;
    }

    std::string value;
    if (inline_value.has_value()) {
      value = *inline_value;
      if (value.empty()) {
        outcome.error = "argument '" + flag + "' must not be empty";
        return outcome;
      }
    } else if (!take_value(argv, index, value, outcome.error)) {
      return outcome;
    }
    if (slot->has_value()) {
      outcome.error = "argument '" + flag + "' was given twice";
      return outcome;
    }
    *slot = value;
  }

  if (!scenario.has_value()) {
    outcome.error = "missing required argument '--scenario'";
    return outcome;
  }
  if (!target.has_value()) {
    outcome.error = "missing required argument '--target'";
    return outcome;
  }
  if (!out.has_value()) {
    outcome.error = "missing required argument '--out'";
    return outcome;
  }
  outcome.ok = true;
  outcome.args.scenario = *scenario;
  outcome.args.target = *target;
  outcome.args.out = *out;
  outcome.args.api_key = api_key.value_or(std::string());
  return outcome;
}

int fail(const std::string& message) {
  std::fprintf(stderr, "infer-bench-cpp: %s\n", message.c_str());
  return kExitRuntimeError;
}

bool write_report(const std::string& path, const std::string& document, std::string& error) {
  std::error_code code;
  const std::filesystem::path output(path);
  if (output.has_parent_path()) {
    std::filesystem::create_directories(output.parent_path(), code);
    if (code) {
      error = "cannot create output directory " + output.parent_path().string() + ": " +
              code.message();
      return false;
    }
  }
  std::ofstream stream(output, std::ios::binary | std::ios::trunc);
  if (!stream) {
    error = "cannot write report to " + path;
    return false;
  }
  stream.write(document.data(), static_cast<std::streamsize>(document.size()));
  stream.flush();
  if (!stream) {
    error = "cannot write report to " + path;
    return false;
  }
  return true;
}

void print_summary(const BenchmarkReport& report) {
  const auto stats = [](const char* name, const std::optional<LatencyStats>& value) {
    if (!value.has_value()) {
      return;
    }
    std::printf("  %-8s p50=%7.2fms p95=%7.2fms p99=%7.2fms\n", name, value->p50, value->p95,
                value->p99);
  };
  std::printf("%s: completed=%lld/%lld failed=%lld error_rate=%.4f duration=%.3fs rps=%.1f\n",
              report.scenario.c_str(), static_cast<long long>(report.completed_requests),
              static_cast<long long>(report.total_requests),
              static_cast<long long>(report.failed_requests), report.error_rate,
              report.duration_s, report.rps);
  stats("ttft", report.ttft_ms);
  stats("itl", report.itl_ms);
  stats("e2e", report.e2e_ms);
}

}  // namespace

int run_cli(int argc, char** argv) {
  std::vector<std::string> args;
  args.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
  for (int i = 1; i < argc; ++i) {
    args.emplace_back(argv[i]);
  }

  const ParseOutcome outcome = parse_args(args);
  if (outcome.help) {
    std::fputs(kUsage.data(), stdout);
    return kExitOk;
  }
  if (!outcome.ok) {
    std::fprintf(stderr, "infer-bench-cpp: %s\n", outcome.error.c_str());
    std::fputs(kUsage.data(), stderr);
    return kExitRuntimeError;
  }

  ScenarioError scenario_error;
  const auto scenario = load_scenario(outcome.args.scenario, &scenario_error);
  if (!scenario.has_value()) {
    return fail(scenario_error.message);
  }

  RunnerError runner_error;
  const auto report =
      run_benchmark(*scenario, outcome.args.target, outcome.args.api_key, &runner_error);
  if (!report.has_value()) {
    return fail("benchmark run failed: " + runner_error.message);
  }

  std::string write_error;
  if (!write_report(outcome.args.out, render_report_json(*report), write_error)) {
    return fail(write_error);
  }
  print_summary(*report);
  std::printf("report written to: %s\n", outcome.args.out.c_str());
  return kExitOk;
}

}  // namespace infer_bench
