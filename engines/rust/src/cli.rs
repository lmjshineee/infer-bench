//! `infer-bench-rs run` command line: argument parsing, exit codes and report writing.
//!
//! Exit-code contract (mirrors `infer-bench`):
//!
//! * `0` -- the run completed and the JSON report was written (this holds even when some
//!   requests failed: failures are data, not a CLI error).
//! * `1` -- usage/runtime problem: bad arguments, unreadable scenario, unusable target,
//!   unwritable output path. Reported as one line on stderr, never as a panic.

use std::path::Path;

use crate::report::BenchmarkReport;
use crate::runner::run_benchmark;
use crate::scenario::load_scenario;

const BIN_NAME: &str = "infer-bench-rs";

const USAGE: &str = "\
USAGE:
    infer-bench-rs run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>]

OPTIONS:
    --scenario <path>   scenario YAML (ScenarioConfig fields)
    --target <url>      base URL of the OpenAI-compatible server
    --out <path>        path of the JSON BenchmarkReport to write
    --api-key <key>     optional bearer token
    -h, --help          print this help
";

/// Parsed `run` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunArgs {
    pub scenario: String,
    pub target: String,
    pub out: String,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Parsed {
    Run(RunArgs),
    Help,
}

fn usage_error(message: impl Into<String>) -> String {
    message.into()
}

/// Parse the argument list (everything after the executable name).
fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let Some(command) = args.first() else {
        return Err(usage_error("missing subcommand, expected 'run'"));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => return Ok(Parsed::Help),
        "run" => {}
        other => {
            return Err(usage_error(format!(
                "unknown subcommand '{other}', expected 'run'"
            )))
        }
    }

    let mut scenario: Option<String> = None;
    let mut target: Option<String> = None;
    let mut out: Option<String> = None;
    let mut api_key: Option<String> = None;

    let mut index = 1usize;
    while index < args.len() {
        let raw = args[index].as_str();
        index += 1;

        if raw == "-h" || raw == "--help" {
            return Ok(Parsed::Help);
        }
        let (flag, inline) = match raw.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value.to_owned())),
            _ => (raw, None),
        };
        if !matches!(flag, "--scenario" | "--target" | "--out" | "--api-key") {
            return Err(usage_error(format!("unrecognized argument '{raw}'")));
        }
        let value = match inline {
            Some(value) => value,
            None => {
                let Some(next) = args.get(index) else {
                    return Err(usage_error(format!("argument '{flag}' needs a value")));
                };
                index += 1;
                next.clone()
            }
        };
        if value.is_empty() {
            return Err(usage_error(format!("argument '{flag}' must not be empty")));
        }
        let slot = match flag {
            "--scenario" => &mut scenario,
            "--target" => &mut target,
            "--out" => &mut out,
            // Only --api-key can be optional.
            _ => &mut api_key,
        };
        if slot.replace(value).is_some() {
            return Err(usage_error(format!("argument '{flag}' was given twice")));
        }
    }

    Ok(Parsed::Run(RunArgs {
        scenario: scenario.ok_or_else(|| usage_error("missing required argument '--scenario'"))?,
        target: target.ok_or_else(|| usage_error("missing required argument '--target'"))?,
        out: out.ok_or_else(|| usage_error("missing required argument '--out'"))?,
        api_key,
    }))
}

/// Write the report exactly like the Python CLI: pretty JSON plus a trailing newline,
/// creating missing parent directories.
pub fn write_report(path: &Path, report: &BenchmarkReport) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
        }
    }
    std::fs::write(path, report.to_json_pretty())
        .map_err(|error| format!("cannot write report to {}: {error}", path.display()))
}

fn print_summary(report: &BenchmarkReport) {
    println!("{}", "-".repeat(56));
    println!("scenario      {}", report.scenario);
    println!("target        {}", report.target_url);
    println!("duration      {:.3} s", report.duration_s);
    println!(
        "requests      {} total, {} ok, {} failed",
        report.total_requests, report.completed_requests, report.failed_requests
    );
    println!("error rate    {:.2}%", report.error_rate * 100.0);
    println!(
        "throughput    {:.2} req/s, {:.2} tok/s",
        report.rps, report.output_tokens_per_sec
    );
    let mut header = format!("{:<9}{:>6}", "metric", "count");
    for name in ["mean", "p50", "p95", "p99", "max"] {
        header.push_str(&format!("{name:>10}"));
    }
    println!("{header}");
    for (name, stats) in [
        ("ttft_ms", &report.ttft_ms),
        ("itl_ms", &report.itl_ms),
        ("e2e_ms", &report.e2e_ms),
    ] {
        match stats {
            Some(stats) => println!(
                "{:<9}{:>6}{:>10.2}{:>10.2}{:>10.2}{:>10.2}{:>10.2}",
                name, stats.count, stats.mean, stats.p50, stats.p95, stats.p99, stats.max
            ),
            None => println!(
                "{:<9}{:>6}{:>10}{:>10}{:>10}{:>10}{:>10}",
                name, "-", "-", "-", "-", "-", "-"
            ),
        }
    }
    if !report.errors.is_empty() {
        let errors: Vec<String> = report
            .errors
            .iter()
            .map(|(kind, count)| format!("{kind}={count}"))
            .collect();
        println!("errors        {}", errors.join(", "));
    }
    println!("{}", "-".repeat(56));
}

/// Run one CLI invocation and return its process exit code.
pub fn run<I>(args: I) -> i32
where
    I: IntoIterator<Item = String>,
{
    let args: Vec<String> = args.into_iter().collect();
    let parsed = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{BIN_NAME}: error: {message}");
            eprint!("{USAGE}");
            return 1;
        }
    };
    let Parsed::Run(args) = parsed else {
        print!("{USAGE}");
        return 0;
    };

    let scenario = match load_scenario(&args.scenario) {
        Ok(scenario) => scenario,
        Err(error) => {
            eprintln!("{BIN_NAME}: error: {error}");
            return 1;
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(std::thread::available_parallelism().map_or(4, |value| value.get()))
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("{BIN_NAME}: error: cannot start Tokio runtime: {error}");
            return 1;
        }
    };

    let report = match runtime.block_on(run_benchmark(
        &scenario,
        &args.target,
        args.api_key.as_deref(),
    )) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("{BIN_NAME}: error: {error}");
            return 1;
        }
    };
    drop(runtime);

    if let Err(message) = write_report(Path::new(&args.out), &report) {
        eprintln!("{BIN_NAME}: error: {message}");
        return 1;
    }

    print_summary(&report);
    println!("report written to: {}", args.out);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{aggregate_report, RequestRecord};

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn parses_all_flags_in_any_order() {
        let parsed = parse_args(&args(&[
            "run",
            "--out",
            "r.json",
            "--target",
            "http://127.0.0.1:8080",
            "--scenario",
            "s.yaml",
            "--api-key",
            "sk-1",
        ]))
        .unwrap();
        assert_eq!(
            parsed,
            Parsed::Run(RunArgs {
                scenario: "s.yaml".to_owned(),
                target: "http://127.0.0.1:8080".to_owned(),
                out: "r.json".to_owned(),
                api_key: Some("sk-1".to_owned()),
            })
        );
    }

    #[test]
    fn supports_equals_syntax_and_optional_api_key() {
        let parsed = parse_args(&args(&[
            "run",
            "--scenario=s.yaml",
            "--target=http://localhost:1",
            "--out=r.json",
        ]))
        .unwrap();
        let Parsed::Run(run) = parsed else {
            panic!("expected a run invocation");
        };
        assert_eq!(run.scenario, "s.yaml");
        assert_eq!(run.target, "http://localhost:1");
        assert_eq!(run.out, "r.json");
        assert_eq!(run.api_key, None);
    }

    #[test]
    fn rejects_usage_errors() {
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args(&["bench"])).is_err());
        assert!(parse_args(&args(&["run", "--scenario", "s.yaml"])).is_err());
        assert!(parse_args(&args(&["run", "--scenario"])).is_err());
        assert!(parse_args(&args(&[
            "run",
            "--scenario",
            "s",
            "--target",
            "t",
            "--out",
            "o",
            "--bogus",
            "x"
        ]))
        .is_err());
        assert!(parse_args(&args(&[
            "run",
            "--scenario",
            "s",
            "--scenario",
            "s2",
            "--target",
            "t",
            "--out",
            "o"
        ]))
        .is_err());
    }

    #[test]
    fn help_is_not_an_error() {
        assert_eq!(parse_args(&args(&["--help"])).unwrap(), Parsed::Help);
        assert_eq!(parse_args(&args(&["run", "--help"])).unwrap(), Parsed::Help);
    }

    #[test]
    fn report_writes_pretty_json_and_creates_parents() {
        let dir = std::env::temp_dir().join(format!(
            "infer-bench-rs-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("nested/report.json");
        let records = vec![RequestRecord::success(
            Some(1.0),
            vec![1.0],
            2.0,
            2,
            Some(200),
        )];
        let report = aggregate_report("s", "http://t", &records, 1.0);
        write_report(&path, &report).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.ends_with('\n'));
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["scenario"], "s");
        assert_eq!(value["completed_requests"], 1);
        assert_eq!(value["ttft_ms"]["count"], 1);
        assert!(value["e2e_ms"].is_object());
        assert!(value.get("errors").is_some());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_scenario_file_returns_exit_code_one() {
        let code = run(args(&[
            "run",
            "--scenario",
            "/nonexistent/scenario.yaml",
            "--target",
            "http://127.0.0.1:1",
            "--out",
            "/tmp/infer-bench-rs-never-written.json",
        ]));
        assert_eq!(code, 1);
    }
}
