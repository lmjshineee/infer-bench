# Changelog

All notable changes to `infer-bench` are documented in this file.

## [0.1.0] - 2026-12-18

Initial release of `infer-bench`, a lightweight OpenAI-compatible (`POST /v1/chat/completions`, `stream=true`) streaming load-testing, SLO regression gating, capacity sweep, and Real-vs-Sim calibration CLI.

### Added

- **Core benchmarking & multi-engine runtime**:
  - `engines`, `mock`, `run`, and `compare` (including `--json-out` for downstream `ci-gate`) across Python (`aiohttp`), Rust (`infer-bench-rs`, supporting `run` and fast `mock`), and C++20 (`infer-bench-cpp`, multi-threaded `libcurl`).
  - Deterministic local Mock SSE server with TTFT/ITL simulation, prefix-cache speedup, and failure/disconnect injection (`--fail-rate`, `--disconnect-after-tokens`).
  - `suite` (multi-engine x multi-scenario x multi-round median matrix + SLO gating) and `sweep` (ascending concurrency ladder + SLO capacity knee discovery).
  - `profile` (`~/.config/infer-bench/profiles.yaml` with `0600` permissions and `--api-key-env` resolution) and `probe` (`/v1/models`, `/health`, `/slots`).
  - `ladder` for collecting per-request `BenchmarkTrace` artifacts across concurrency steps, plus `--version` / `-V` CLI flag.
- **Offline dashboards, datasets & CI gates**:
  - `report` generating zero-external-dependency single-file HTML5 + inline SVG dashboards for `run`, `suite`, `sweep`, `parity`, and `calibration` JSON artifacts.
  - `dataset.py` supporting OpenAI Chat, ShareGPT, and plain `prompt` JSONL datasets, deterministic bucket sampling (`run --dataset`, `ladder --dataset`), and reasoning/content split (`reasoning_content` / `content`).
  - `ci-gate` exporting strict JUnit XML and GitHub Actions Markdown summaries from `compare`, `suite`, `sweep`, and `parity` reports.
- **`llm_server` parity & calibration integration** (requires an external local `llm_server` checkout via `--llm-server-dir`):
  - `parity` and `parity-ladder` for replaying measured traces through `llm_server` and quantifying Real-vs-Sim deltas.
  - `calibrate` for holdout-isolated cost model parameter fitting (`Before` vs `After` parity + TypeScript profile snippet generation).
- **Security, reliability & CI hardening**:
  - Structured, JSON-escaped, and HTML-escaped API key redaction (`_redaction.py`), `0600` atomic profile writes (`O_NOFOLLOW`), strict path/URL/header validation, finite-number fail-closed gates, unified `SplitMix64` PRNG across Python/Rust/C++, 4 MiB bounded SSE line buffering, and GitHub Actions CI (`.github/workflows/ci.yml`).
