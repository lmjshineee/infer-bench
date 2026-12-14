//! Thin binary wrapper: all logic lives in the library so it stays unit-testable.

use std::process::ExitCode;

fn main() -> ExitCode {
    let code = infer_bench_rs::cli::run(std::env::args().skip(1));
    ExitCode::from(code as u8)
}
