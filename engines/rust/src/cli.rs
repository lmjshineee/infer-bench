//! `infer-bench-rs` command line: argument parsing, exit codes and report writing.
//!
//! Exit-code contract (mirrors `infer-bench`):
//!
//! * `0` -- the run completed and the JSON report was written (this holds even when some
//!   requests failed: failures are data, not a CLI error), or the mock server shut down
//!   cleanly after SIGINT/SIGTERM.
//! * `1` -- usage/runtime problem: bad arguments, unreadable scenario, unusable target,
//!   unwritable output path, unbindable mock address. Reported as one line on stderr,
//!   never as a panic.

use std::io::Write;
use std::path::Path;

use crate::mock::{self, MockConfig};
use crate::report::BenchmarkReport;
use crate::runner::run_benchmark;
use crate::scenario::load_scenario;

const BIN_NAME: &str = "infer-bench-rs";

const USAGE: &str = "\
USAGE:
    infer-bench-rs run --scenario <path.yaml> --target <base_url> --out <report.json> [--api-key <key>]
    infer-bench-rs mock [--host <host>] [--port <port>] [--ttft-ms <ms>] [--itl-ms <ms>] \
[--output-tokens <n>] [--prefix-factor <factor>]

RUN OPTIONS:
    --scenario <path>      scenario YAML (ScenarioConfig fields)
    --target <url>         base URL of the OpenAI-compatible server
    --out <path>           path of the JSON BenchmarkReport to write
    --api-key <key>        optional bearer token

MOCK OPTIONS (a value may also be written as --flag=value):
    --host <host>          bind address (default 127.0.0.1)
    --port <port>          bind port; 0 asks the OS for a free port (default 0)
    --ttft-ms <ms>         time to first token, prefix-cache hit scaled by --prefix-factor
                           (default 5)
    --itl-ms <ms>          inter-token latency (default 1)
    --output-tokens <n>    tokens per response when the request omits max_tokens (default 8)
    --prefix-factor <f>    TTFT multiplier for an already-seen prompt prefix (default 1.0)

    -h, --help             print this help

`mock` prints its listening URL on stdout and exits 0 on SIGINT/SIGTERM.
";

/// Parsed `run` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunArgs {
    pub scenario: String,
    pub target: String,
    pub out: String,
    pub api_key: Option<String>,
}

/// Parsed `mock` invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct MockArgs {
    pub config: MockConfig,
}

#[derive(Debug, Clone, PartialEq)]
enum Parsed {
    Run(RunArgs),
    Mock(MockArgs),
    Help,
}

fn usage_error(message: impl Into<String>) -> String {
    message.into()
}

/// Parse the argument list (everything after the executable name).
fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let Some(command) = args.first() else {
        return Err(usage_error("missing subcommand, expected 'run' or 'mock'"));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => Ok(Parsed::Help),
        "run" => parse_run_args(&args[1..]),
        "mock" => parse_mock_args(&args[1..]),
        other => Err(usage_error(format!(
            "unknown subcommand '{other}', expected 'run' or 'mock'"
        ))),
    }
}

/// Parse the flags of the `run` subcommand.
fn parse_run_args(args: &[String]) -> Result<Parsed, String> {
    let mut scenario: Option<String> = None;
    let mut target: Option<String> = None;
    let mut out: Option<String> = None;
    let mut api_key: Option<String> = None;

    let mut index = 0usize;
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

/// Parse the flags of the `mock` subcommand; every flag is optional.
fn parse_mock_args(args: &[String]) -> Result<Parsed, String> {
    let mut config = MockConfig::default();
    let mut seen: Vec<&str> = Vec::new();

    let mut index = 0usize;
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
        if !matches!(
            flag,
            "--host"
                | "--port"
                | "--ttft-ms"
                | "--itl-ms"
                | "--output-tokens"
                | "--prefix-factor"
        ) {
            return Err(usage_error(format!("unrecognized argument '{raw}'")));
        }
        if seen.contains(&flag) {
            return Err(usage_error(format!("argument '{flag}' was given twice")));
        }
        seen.push(flag);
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
        match flag {
            "--host" => config.host = value,
            "--port" => {
                config.port = value.parse::<u16>().map_err(|_| {
                    usage_error(format!(
                        "argument '--port' expects an integer in 0..=65535, got '{value}'"
                    ))
                })?
            }
            "--ttft-ms" => config.ttft_ms = parse_seconds("--ttft-ms", &value)?,
            "--itl-ms" => config.itl_ms = parse_seconds("--itl-ms", &value)?,
            "--output-tokens" => {
                config.output_tokens = value.parse::<u32>().map_err(|_| {
                    usage_error(format!(
                        "argument '--output-tokens' expects an integer, got '{value}'"
                    ))
                })?
            }
            // `seen` above guarantees this is `--prefix-factor`.
            _ => config.prefix_factor = parse_seconds("--prefix-factor", &value)?,
        }
    }

    config.validate()?;
    Ok(Parsed::Mock(MockArgs { config }))
}

/// Parse a non-negative, finite duration/multiplier given in milliseconds.
fn parse_seconds(flag: &str, value: &str) -> Result<f64, String> {
    let parsed = value.parse::<f64>().map_err(|_| {
        usage_error(format!("argument '{flag}' expects a number, got '{value}'"))
    })?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(usage_error(format!(
            "argument '{flag}' expects a finite value >= 0, got '{value}'"
        )));
    }
    Ok(parsed)
}

/// Build the multi-threaded Tokio runtime used by both subcommands.
fn build_runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(std::thread::available_parallelism().map_or(4, |value| value.get()))
        .enable_all()
        .build()
        .map_err(|error| format!("cannot start Tokio runtime: {error}"))
}

/// Announce the bound URL immediately; a load script may start reading it right away.
fn announce_listening(url: &str) -> Result<(), String> {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{BIN_NAME} mock listening on {url}")
        .and_then(|()| stdout.flush())
        .map_err(|error| format!("cannot write the listening URL to stdout: {error}"))
}

/// Resolve when the process is asked to stop (SIGINT or SIGTERM).
#[cfg(unix)]
fn shutdown_signals() -> Result<impl std::future::Future<Output = ()>, String> {
    use tokio::signal::unix::{signal, SignalKind};

    let mut interrupt = signal(SignalKind::interrupt())
        .map_err(|error| format!("cannot install the SIGINT handler: {error}"))?;
    let mut terminate = signal(SignalKind::terminate())
        .map_err(|error| format!("cannot install the SIGTERM handler: {error}"))?;
    Ok(async move {
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
        }
    })
}

#[cfg(not(unix))]
fn shutdown_signals() -> Result<impl std::future::Future<Output = ()>, String> {
    Ok(async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            eprintln!("{BIN_NAME}: warning: cannot listen for Ctrl-C: {error}");
        }
    })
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
    match parsed {
        Parsed::Help => {
            print!("{USAGE}");
            0
        }
        Parsed::Run(args) => run_benchmark_command(args),
        Parsed::Mock(args) => run_mock_command(args),
    }
}

/// `run`: load-test one target and write the JSON report.
fn run_benchmark_command(args: RunArgs) -> i32 {
    let scenario = match load_scenario(&args.scenario) {
        Ok(scenario) => scenario,
        Err(error) => {
            eprintln!("{BIN_NAME}: error: {error}");
            return 1;
        }
    };

    let runtime = match build_runtime() {
        Ok(runtime) => runtime,
        Err(message) => {
            eprintln!("{BIN_NAME}: error: {message}");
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

/// `mock`: serve until SIGINT/SIGTERM, then exit 0 (or 1 on a startup error).
fn run_mock_command(args: MockArgs) -> i32 {
    let config = args.config;
    if let Err(message) = config.validate() {
        eprintln!("{BIN_NAME}: error: {message}");
        return 1;
    }

    let runtime = match build_runtime() {
        Ok(runtime) => runtime,
        Err(message) => {
            eprintln!("{BIN_NAME}: error: {message}");
            return 1;
        }
    };

    let outcome = runtime.block_on(async move {
        // Install the handlers before the socket is announced so an early signal is seen.
        let shutdown = shutdown_signals()?;
        let (listener, address) = mock::bind(&config).await?;
        announce_listening(&mock::listening_url(&config.host, address.port()))?;
        mock::serve(listener, config, shutdown).await
    });
    drop(runtime);

    match outcome {
        Ok(()) => 0,
        Err(message) => {
            eprintln!("{BIN_NAME}: error: {message}");
            1
        }
    }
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
        assert_eq!(parse_args(&args(&["mock", "--help"])).unwrap(), Parsed::Help);
    }

    #[test]
    fn mock_defaults_match_the_v1d_contract() {
        let parsed = parse_args(&args(&["mock"])).unwrap();
        assert_eq!(
            parsed,
            Parsed::Mock(MockArgs {
                config: MockConfig::default()
            })
        );
        let Parsed::Mock(mock) = parsed else {
            panic!("expected a mock invocation");
        };
        assert_eq!(mock.config.host, "127.0.0.1");
        assert_eq!(mock.config.port, 0);
        assert_eq!(mock.config.ttft_ms, 5.0);
        assert_eq!(mock.config.itl_ms, 1.0);
        assert_eq!(mock.config.output_tokens, 8);
        assert_eq!(mock.config.prefix_factor, 1.0);
    }

    #[test]
    fn mock_parses_every_flag_in_any_order() {
        for values in [
            vec![
                "mock",
                "--host",
                "0.0.0.0",
                "--port",
                "9123",
                "--ttft-ms",
                "12.5",
                "--itl-ms",
                "0.5",
                "--output-tokens",
                "4",
                "--prefix-factor",
                "0.25",
            ],
            vec![
                "mock",
                "--prefix-factor=0.25",
                "--output-tokens=4",
                "--itl-ms=0.5",
                "--ttft-ms=12.5",
                "--port=9123",
                "--host=0.0.0.0",
            ],
        ] {
            let parsed = parse_args(&args(&values)).unwrap();
            let Parsed::Mock(mock) = parsed else {
                panic!("expected a mock invocation");
            };
            assert_eq!(mock.config.host, "0.0.0.0");
            assert_eq!(mock.config.port, 9123);
            assert_eq!(mock.config.ttft_ms, 12.5);
            assert_eq!(mock.config.itl_ms, 0.5);
            assert_eq!(mock.config.output_tokens, 4);
            assert_eq!(mock.config.prefix_factor, 0.25);
        }
    }

    #[test]
    fn mock_rejects_usage_errors() {
        for values in [
            vec!["mock", "--bogus", "1"],
            vec!["mock", "--port"],
            vec!["mock", "--port=65536"],
            vec!["mock", "--port=-1"],
            vec!["mock", "--ttft-ms", "abc"],
            vec!["mock", "--ttft-ms", "-1"],
            vec!["mock", "--itl-ms", "NaN"],
            vec!["mock", "--prefix-factor", "inf"],
            vec!["mock", "--output-tokens", "0"],
            vec!["mock", "--output-tokens", "8.5"],
            vec!["mock", "--host", ""],
            vec!["mock", "--host", "h", "--host", "h2"],
        ] {
            assert!(
                parse_args(&args(&values)).is_err(),
                "should be rejected: {values:?}"
            );
        }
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
