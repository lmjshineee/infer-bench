//! End-to-end v3 contract tests (SPEC §8.3 / §8.4) for the Rust runner.
//!
//! A hand-written TCP stub records every request's headers and JSON body, then replies
//! with scripted SSE bodies so warm-up, `include_usage`, `extra_headers`, `usage`
//! validation and the non-2xx-priority hard rule are exercised through the real HTTP
//! client, SSE decoder and aggregation.

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use infer_bench_rs::report::BenchmarkReport;
use infer_bench_rs::runner::run_benchmark;
use infer_bench_rs::scenario::ScenarioConfig;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// `(status_code, tcp_write_segments)` returned for one request.
type ResponsePlan = (u16, Vec<Vec<u8>>);
type Responder = Arc<dyn Fn(usize, &RecordedRequest) -> ResponsePlan + Send + Sync + 'static>;

#[derive(Debug, Clone)]
struct RecordedRequest {
    /// Lowercased header names with their values in wire order.
    headers: Vec<(String, String)>,
    body: Value,
}

impl RecordedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        let lowered = name.to_ascii_lowercase();
        self.headers
            .iter()
            .rev()
            .find(|(key, _)| *key == lowered)
            .map(|(_, value)| value.as_str())
    }

    fn header_count(&self, name: &str) -> usize {
        let lowered = name.to_ascii_lowercase();
        self.headers
            .iter()
            .filter(|(key, _)| *key == lowered)
            .count()
    }

    fn prompt(&self) -> &str {
        self.body["messages"][0]["content"]
            .as_str()
            .expect("request body must carry a prompt")
    }
}

struct StubServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn spawn_server(responder: Responder) -> StubServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let counter = Arc::new(AtomicUsize::new(0));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let index = counter.fetch_add(1, Ordering::SeqCst);
            let responder = Arc::clone(&responder);
            let recorded = Arc::clone(&recorded);
            tokio::spawn(async move {
                serve_connection(stream, index, responder, recorded).await;
            });
        }
    });
    StubServer {
        base_url: format!("http://{addr}"),
        requests,
        handle,
    }
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

fn parse_headers(raw: &str) -> Vec<(String, String)> {
    raw.lines()
        .skip(1)
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| {
            (
                name.trim().to_ascii_lowercase(),
                value.trim().to_owned(),
            )
        })
        .collect()
}

async fn serve_connection(
    mut stream: TcpStream,
    index: usize,
    responder: Responder,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
) {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
        }
        if let Some(end) = find_header_end(&buffer) {
            break end;
        }
    };

    let header_text = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let headers = parse_headers(&header_text);
    let content_length = headers
        .iter()
        .find(|(name, _)| name == "content-length")
        .and_then(|(_, value)| value.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buffer[header_end..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => body.extend_from_slice(&chunk[..read]),
        }
    }
    let parsed: Value = serde_json::from_slice(&body).expect("request body is JSON");
    let request = RecordedRequest {
        headers,
        body: parsed,
    };
    recorded
        .lock()
        .expect("requests lock")
        .push(request.clone());

    let (status, segments) = responder(index, &request);
    let reason = match status {
        200 => "OK",
        429 => "Too Many Requests",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         content-type: text/event-stream\r\n\
         cache-control: no-cache\r\n\
         content-length: {}\r\n\
         connection: close\r\n\
         \r\n",
        segments.iter().map(Vec::len).sum::<usize>()
    );
    if stream.write_all(header.as_bytes()).await.is_err() {
        return;
    }
    let _ = stream.flush().await;
    for segment in segments {
        if stream.write_all(&segment).await.is_err() {
            return;
        }
        let _ = stream.flush().await;
    }
    let _ = stream.shutdown().await;
}

fn sse(payload: &Value) -> Vec<u8> {
    format!("data: {payload}\n\n").into_bytes()
}

fn token_frame(text: &str) -> Vec<u8> {
    sse(&serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}],
    }))
}

fn usage_frame(completion_tokens: Value) -> Vec<u8> {
    sse(&serde_json::json!({
        "id": "chatcmpl-usage",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 12, "completion_tokens": completion_tokens, "total_tokens": 22},
    }))
}

fn done_frame() -> Vec<u8> {
    b"data: [DONE]\n\n".to_vec()
}

fn ok_stream(tokens: &[&str]) -> Vec<Vec<u8>> {
    let mut segments: Vec<Vec<u8>> = tokens.iter().map(|text| token_frame(text)).collect();
    segments.push(done_frame());
    segments
}

fn v3_scenario() -> ScenarioConfig {
    let mut scenario = ScenarioConfig {
        name: "v3-stub".to_owned(),
        num_requests: 2,
        max_concurrency: 1,
        prompt_chars: 96,
        max_tokens: 4,
        timeout_s: 5.0,
        warmup_requests: 2,
        include_usage: true,
        ..ScenarioConfig::default()
    };
    scenario
        .extra_headers
        .insert("X-Tenant-Id".to_owned(), "bench-v3".to_owned());
    scenario
        .extra_headers
        .insert("X-Trace-Tag".to_owned(), "real-target".to_owned());
    scenario
}

#[tokio::test]
async fn warmup_is_discarded_and_every_request_carries_headers_and_stream_options() {
    // indices 0..2 are warm-up, index 2 is the adversarial 429, index 3 is the measured 200.
    let server = spawn_server(Arc::new(|index, _request| match index {
        0 | 1 => (200, ok_stream(&["warm"])),
        2 => (
            429,
            vec![b"data: [DONE]\n\n".to_vec(), b"data: {not json}\n\n".to_vec()],
        ),
        _ => {
            let mut segments = ok_stream(&["hi", " end"]);
            // Usage arrives as a choices: [] frame after the tokens and before [DONE].
            segments.pop();
            segments.push(usage_frame(serde_json::json!(10)));
            segments.push(done_frame());
            (200, segments)
        }
    }))
    .await;

    let report = run_benchmark(&v3_scenario(), &server.base_url, Some("sk-v3-secret"))
        .await
        .expect("benchmark run");

    let requests = server.requests.lock().expect("requests lock");
    assert_eq!(requests.len(), 4, "2 warm-up + 2 measured requests");
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(
            request.header("authorization"),
            Some("Bearer sk-v3-secret"),
            "request {index}"
        );
        assert_eq!(
            request.header("x-tenant-id"),
            Some("bench-v3"),
            "request {index}"
        );
        assert_eq!(
            request.header("x-trace-tag"),
            Some("real-target"),
            "request {index}"
        );
        assert_eq!(
            request.body.get("stream_options"),
            Some(&serde_json::json!({"include_usage": true})),
            "request {index}"
        );
    }
    for request in requests.iter().take(2) {
        assert!(
            request.prompt().starts_with("warmup-"),
            "warm-up prompt was {}",
            request.prompt()
        );
    }
    for request in requests.iter().skip(2) {
        assert!(
            !request.prompt().starts_with("warmup-"),
            "measured prompt must not be a warm-up prompt"
        );
    }

    // Warm-up results are discarded: only the 2 measured requests appear in the report.
    assert_eq!(report.total_requests, 2);
    assert_eq!(report.completed_requests, 1);
    assert_eq!(report.failed_requests, 1);
    assert_eq!(report.error_rate, 0.5);
    // SPEC §8.4: 429 wins over the [DONE] / invalid JSON inside the body.
    assert_eq!(
        report.errors,
        BTreeMap::from([("http_429".to_owned(), 1u64)])
    );
    let ttft = report.ttft_ms.as_ref().expect("ttft stats");
    let e2e = report.e2e_ms.as_ref().expect("e2e stats");
    assert_eq!(ttft.count, 1);
    assert_eq!(e2e.count, 1);
    // The single completed request reports 10 completion_tokens (usage), not 2 deltas.
    assert!((report.output_tokens_per_sec * report.duration_s - 10.0).abs() < 1e-6);
    // 3 tokens? No: 2 delta chunks -> 1 ITL sample.
    assert_eq!(report.itl_ms.as_ref().expect("itl stats").count, 1);
}

#[tokio::test]
async fn usage_completion_tokens_replaces_delta_count_and_falls_back_when_absent() {
    let with_usage = spawn_server(Arc::new(|_index, _request| {
        let mut segments = ok_stream(&["a", "b", "c"]);
        segments.pop();
        segments.push(usage_frame(serde_json::json!(42)));
        segments.push(done_frame());
        (200, segments)
    }))
    .await;
    let mut scenario = v3_scenario();
    scenario.warmup_requests = 0;
    scenario.num_requests = 1;
    let report = run_benchmark(&scenario, &with_usage.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    assert!((report.output_tokens_per_sec * report.duration_s - 42.0).abs() < 1e-6);

    let without_usage = spawn_server(Arc::new(|_index, _request| (200, ok_stream(&["a", "b", "c"]))))
        .await;
    let report = run_benchmark(&scenario, &without_usage.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    assert!((report.output_tokens_per_sec * report.duration_s - 3.0).abs() < 1e-6);
}

#[tokio::test]
async fn malformed_usage_is_invalid_payload_and_never_a_success() {
    for bad_usage in [
        serde_json::json!("ten"),
        serde_json::json!(10.0),
        serde_json::json!(-3),
        serde_json::json!(true),
    ] {
        let response_usage = bad_usage.clone();
        let server = spawn_server(Arc::new(move |_index, _request| {
            let mut segments = ok_stream(&["a", "b"]);
            segments.pop();
            segments.push(usage_frame(response_usage.clone()));
            segments.push(done_frame());
            (200, segments)
        }))
        .await;
        let mut scenario = v3_scenario();
        scenario.warmup_requests = 0;
        scenario.num_requests = 1;
        let report = run_benchmark(&scenario, &server.base_url, None)
            .await
            .expect("benchmark run");
        assert_eq!(report.completed_requests, 0, "usage={bad_usage:?}");
        assert_eq!(report.failed_requests, 1, "usage={bad_usage:?}");
        assert_eq!(
            report.errors,
            BTreeMap::from([("invalid_payload".to_owned(), 1u64)]),
            "usage={bad_usage:?}"
        );
        assert!(report.ttft_ms.is_none(), "usage={bad_usage:?}");
        assert!(report.itl_ms.is_none(), "usage={bad_usage:?}");
        assert!(report.e2e_ms.is_none(), "usage={bad_usage:?}");
    }

    // `usage: null` is legal and simply means "no usage observed".
    let ok_null_usage = spawn_server(Arc::new(|_index, _request| {
        let mut segments = ok_stream(&["a"]);
        segments.pop();
        segments.push(
            sse(&serde_json::json!({"choices": [], "usage": null})),
        );
        segments.push(done_frame());
        (200, segments)
    }))
    .await;
    let mut scenario = v3_scenario();
    scenario.warmup_requests = 0;
    scenario.num_requests = 1;
    let report = run_benchmark(&scenario, &ok_null_usage.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    assert!((report.output_tokens_per_sec * report.duration_s - 1.0).abs() < 1e-6);
}

#[tokio::test]
async fn usage_only_frame_does_not_trigger_ttft_or_itl() {
    let server = spawn_server(Arc::new(|_index, _request| {
        (
            200,
            vec![usage_frame(serde_json::json!(7)), done_frame()],
        )
    }))
    .await;
    let mut scenario = v3_scenario();
    scenario.warmup_requests = 0;
    scenario.num_requests = 1;
    let report = run_benchmark(&scenario, &server.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    assert!(report.ttft_ms.is_none(), "usage-only frame must not start TTFT");
    assert!(report.itl_ms.is_none());
    assert!(report.e2e_ms.is_some());
    assert!((report.output_tokens_per_sec * report.duration_s - 7.0).abs() < 1e-6);
}

#[tokio::test]
async fn non_2xx_priority_holds_even_when_body_contains_done_or_garbage() {
    for status in [429u16, 500, 503] {
        let server = spawn_server(Arc::new(move |_index, _request| {
            (
                status,
                vec![
                    b"data: [DONE]\n\n".to_vec(),
                    token_frame("should not be parsed"),
                    b"data: {not json}\n\n".to_vec(),
                ],
            )
        }))
        .await;
        let mut scenario = v3_scenario();
        scenario.warmup_requests = 0;
        scenario.num_requests = 1;
        let report = run_benchmark(&scenario, &server.base_url, None)
            .await
            .expect("benchmark run");
        assert_eq!(report.completed_requests, 0, "status {status}");
        assert_eq!(
            report.errors,
            BTreeMap::from([(format!("http_{status}"), 1u64)]),
            "status {status}"
        );
        assert!(report.ttft_ms.is_none());
        assert!(report.itl_ms.is_none());
        assert!(report.e2e_ms.is_none());
    }
}

#[tokio::test]
async fn explicit_api_key_overrides_extra_authorization_header() {
    let server = spawn_server(Arc::new(|_index, _request| (200, ok_stream(&["a"])))).await;
    let mut scenario = v3_scenario();
    scenario.warmup_requests = 0;
    scenario.num_requests = 1;
    scenario
        .extra_headers
        .insert("authorization".to_owned(), "Bearer stale".to_owned());

    let report = run_benchmark(&scenario, &server.base_url, Some("sk-real"))
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    let requests = server.requests.lock().expect("requests lock");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].header("authorization"), Some("Bearer sk-real"));
    assert_eq!(requests[0].header_count("authorization"), 1);
    assert_eq!(requests[0].header("x-tenant-id"), Some("bench-v3"));
}

#[tokio::test]
async fn include_usage_false_omits_stream_options() {
    let server = spawn_server(Arc::new(|_index, _request| (200, ok_stream(&["a"])))).await;
    let mut scenario = v3_scenario();
    scenario.warmup_requests = 0;
    scenario.num_requests = 1;
    scenario.include_usage = false;
    let report = run_benchmark(&scenario, &server.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 1);
    let requests = server.requests.lock().expect("requests lock");
    assert!(requests[0].body.get("stream_options").is_none());
    // extra_headers still apply without include_usage.
    assert_eq!(requests[0].header("x-tenant-id"), Some("bench-v3"));
}

#[test]
fn binary_rejects_invalid_v3_scenarios_and_headers_with_exit_code_one() {
    let bin = env!("CARGO_BIN_EXE_infer-bench-rs");
    let dir = std::env::temp_dir().join(format!(
        "infer-bench-rs-v3-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let cases = [
        "name: bad\nwarmup_requests: -1\n",
        "name: bad\nwarmup_requests: true\n",
        "name: bad\ninclude_usage: \"yes\"\n",
        "name: bad\ninclude_usage: 1\n",
        "name: bad\nextra_headers:\n  X-Num: 7\n",
        "name: bad\nextra_headers:\n  \"\": v\n",
        "name: bad\nextra_headers:\n  X-Bad: \"v\\nnext\"\n",
        // Structurally valid YAML, but not a usable HTTP header name: must fail up front.
        "name: ok\nnum_requests: 1\nmax_concurrency: 1\nextra_headers:\n  \"X Bad Name\": v\n",
    ];
    for (index, content) in cases.iter().enumerate() {
        let scenario_path = dir.join(format!("bad_{index}.yaml"));
        std::fs::write(&scenario_path, content).unwrap();
        let out = dir.join(format!("never_{index}.json"));
        let output = Command::new(bin)
            .args([
                "run",
                "--scenario",
                scenario_path.to_str().unwrap(),
                "--target",
                "http://127.0.0.1:1",
                "--out",
                out.to_str().unwrap(),
            ])
            .output()
            .expect("binary runs");
        assert_eq!(
            output.status.code(),
            Some(1),
            "case {index} should exit 1: {content:?}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !out.exists(),
            "case {index} must not write a report file"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn report_json_stays_schema_compatible() {
    // Defensive: the v3 changes must not add/rename a single BenchmarkReport field.
    let mut report = BenchmarkReport {
        scenario: "s".to_owned(),
        target_url: "http://t".to_owned(),
        total_requests: 0,
        completed_requests: 0,
        failed_requests: 0,
        error_rate: 0.0,
        duration_s: 0.0,
        rps: 0.0,
        output_tokens_per_sec: 0.0,
        ttft_ms: None,
        itl_ms: None,
        e2e_ms: None,
        errors: BTreeMap::new(),
    };
    let value = serde_json::to_value(&report).unwrap();
    let object = value.as_object().expect("report is an object");
    assert_eq!(object.len(), 13, "BenchmarkReport has exactly 13 fields");
    report.errors.insert("http_429".to_owned(), 1);
    let value = serde_json::to_value(&report).unwrap();
    assert_eq!(value["errors"]["http_429"], 1);
}
