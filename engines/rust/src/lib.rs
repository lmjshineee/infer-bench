//! High-performance Rust load generator for OpenAI-compatible SSE endpoints.
//!
//! The crate is intentionally split so every piece of the measurement contract is
//! unit-testable without a network:
//!
//! * [`scenario`] -- YAML scenario loading/validation and deterministic prompt generation.
//! * [`sse`] -- incremental, framing-immune SSE line/`data:` payload decoder.
//! * [`metrics`] -- per-request records, linear-interpolation percentiles, aggregation.
//! * [`report`] -- the JSON report shape that mirrors `src/infer_bench/schemas.py`.
//! * [`runner`] -- the concurrent Tokio HTTP client that measures TTFT/ITL/E2E.
//! * [`mock`] -- the Tokio/Hyper mock SSE target (`mock` subcommand) with keep-alive.
//! * [`cli`] -- the `run` / `mock` subcommand argument parsing and exit-code contract.

pub mod cli;
pub mod metrics;
pub mod mock;
pub mod report;
pub mod runner;
pub mod scenario;
pub mod sse;
