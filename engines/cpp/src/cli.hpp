// `infer-bench-cpp run` command line: argument parsing, exit codes and report writing.
//
// Exit-code contract (mirrors `infer-bench`):
//
// * `0` -- the run completed and the JSON report was written. This holds even when some
//   requests failed: failures are data, not a CLI error.
// * `1` -- usage/runtime problem: bad arguments, unreadable scenario, unusable target,
//   unwritable output path. Reported as one line on stderr.

#pragma once

namespace infer_bench {

// Returns the process exit code.
int run_cli(int argc, char** argv);

}  // namespace infer_bench
