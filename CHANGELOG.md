# Changelog

All notable changes to `infer-bench` are documented in this file.

## [0.4.0] - 2026-12-19

### Added

- **Managed local `llama-server` CLI integration**: Added `--llama-model`, `--llama-bin`, `--llama-host`, `--llama-port`, `--llama-parallel`, `--llama-ctx-size`, `--llama-gpu-layers`, `--llama-alias`, `--llama-cache-prompt`/`--no-llama-cache-prompt`, `--llama-slots`/`--no-llama-slots`, and `--llama-startup-timeout` to `infer-bench ladder` and `infer-bench prefix-ab` (mutually exclusive with `--target`/`--profile`, fail-closed on orphan flags or missing model files), automatically recording GGUF SHA-256 provenance, reporting `model sha256:` in CLI output, and cleaning up the managed subprocess on exit.

### Changed

- **Upfront `LlamaServerConfig` validation**: Tightened port bounds to `1 <= port <= 65535` and rejected `CR`/`LF`/`NUL` control characters in `model_path`, `host`, `alias`, `api_key`, and `executable` before subprocess launch.

## [0.3.0] - 2026-12-18

### Added

- **Offline HTML/SVG dashboard for `prefix_cache_ab.json`**: Added `detect_prefix_ab_report`, `load_prefix_ab_report`, `render_prefix_ab_html`, and `write_prefix_ab_html` in `dashboard.py`, wired `infer-bench report` to auto-route `prefix_cache_ab.json` (fail-closed if `--trace` is passed), and added `--html-out` to `infer-bench prefix-ab`.
- **Calibration CI gate support**: Added `CalibrationReport` (`calibration.json`) support in `ci_gate.py` and `infer-bench ci-gate`, exporting JUnit XML (`[fit]` / `[holdout]` step testcases) and GitHub Actions Markdown summaries (`Score Convergence` and `Parameter Changes` tables) with finite-score fail-closed checks and full secret redaction.

## [0.2.0] - 2026-12-18

### Added

- **`prefix-ab` CLI subcommand**: Exposed `run_prefix_cache_ab` as `infer-bench prefix-ab` (supporting `--profile`, `--dataset`, `--dataset-bucket`, `--shared-prefix`, `--temperature`, `--ttft-mode`, and `--json`) to run paired cold (`cache_prompt=false`) vs. warm (`cache_prompt=true`) benchmarks and write `cold_trace.json`, `warm_trace.json`, and `prefix_cache_ab.json` with full secret redaction.
- **Multi-platform native Release workflow** (`.github/workflows/release.yml`): Added tag-triggered (`v*`) builds and smoke tests for Python wheel/sdist, Linux `x86_64` and macOS `arm64` native binaries (`infer-bench-rs`, `infer-bench-cpp`), and automatic GitHub Release publishing with `SHA256SUMS.txt`.

### Changed

- **Node.js 24 native GitHub Actions**: Upgraded CI workflow (`.github/workflows/ci.yml`) from `actions/checkout@v4` and `astral-sh/setup-uv@v5` to `actions/checkout@v7` and `astral-sh/setup-uv@v10.4.2`, eliminating Node.js 20 deprecation warnings.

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
