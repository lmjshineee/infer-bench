//! End-to-end contract tests for the runner: a hand-written TCP server plays the role of
//! the OpenAI-compatible SSE endpoint, so every assertion below exercises the real HTTP
//! client, the real incremental SSE decoder and the real aggregation.
//!
//! The stub server deliberately frustrates the client:
//!
//! * one `data:` frame is split across two TCP writes (half-line / sticky-chunk safety),
//! * responses are close-delimited (no `content-length`, no chunked encoding),
//! * failures (non-2xx, truncated stream, invalid JSON) are mixed with successes to prove
//!   SPEC §5 error isolation rather than reading it off a unit test alone.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use infer_bench_rs::metrics::aggregate_report;
use infer_bench_rs::report::BenchmarkReport;
use infer_bench_rs::runner::run_benchmark;
use infer_bench_rs::scenario::ScenarioConfig;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// `(status_code, tcp_write_segments)` returned for one request.
type ResponsePlan = (u16, Vec<Vec<u8>>);
type Responder = Arc<dyn Fn(usize, &[u8]) -> ResponsePlan + Send + Sync + 'static>;

struct StubServer {
    base_url: String,
    requests: Arc<Mutex<Vec<Vec<u8>>>>,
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

async fn serve_connection(
    mut stream: TcpStream,
    index: usize,
    responder: Responder,
    recorded: Arc<Mutex<Vec<Vec<u8>>>>,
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

    let headers = String::from_utf8_lossy(&buffer[..header_end]).to_ascii_lowercase();
    let content_length = headers
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buffer[header_end..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => body.extend_from_slice(&chunk[..read]),
        }
    }
    recorded.lock().expect("requests lock").push(body.clone());

    let (status, segments) = responder(index, &body);
    let reason = if status == 200 { "OK" } else { "Error" };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         content-type: text/event-stream\r\n\
         cache-control: no-cache\r\n\
         connection: close\r\n\
         \r\n"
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
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let _ = stream.shutdown().await;
}

fn token_frame(text: &str) -> Vec<u8> {
    let payload = serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}],
    });
    format!("data: {payload}\n\n").into_bytes()
}

fn finish_frame() -> Vec<u8> {
    let payload = serde_json::json!({
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    });
    format!("data: {payload}\n\n").into_bytes()
}

fn done_frame() -> Vec<u8> {
    b"data: [DONE]\n\n".to_vec()
}

/// A whole successful SSE body, with one frame deliberately torn in half.
fn ok_segments(tokens: usize) -> Vec<Vec<u8>> {
    let mut segments: Vec<Vec<u8>> = Vec::new();
    let first = token_frame("token0");
    let (head, tail) = first.split_at(first.len() / 2);
    segments.push(head.to_vec());
    segments.push(tail.to_vec());
    for index in 1..tokens {
        segments.push(token_frame(&format!("token{index}")));
    }
    segments.push(finish_frame());
    segments.push(done_frame());
    segments
}

fn scenario(num_requests: usize, max_concurrency: usize) -> ScenarioConfig {
    ScenarioConfig {
        name: "stub".to_owned(),
        num_requests,
        max_concurrency,
        prompt_chars: 96,
        shared_prefix_ratio: 0.5,
        max_tokens: 3,
        timeout_s: 5.0,
        ..ScenarioConfig::default()
    }
}

fn assert_json_matches_benchmark_report(report: &BenchmarkReport) {
    // Round-trip through JSON and assert the exact key set `BenchmarkReport.from_dict`
    // requires, so a renamed/dropped field can never silently pass.
    let value = serde_json::to_value(report).expect("report is serializable");
    let object = value.as_object().expect("report is a JSON object");
    let expected = [
        "scenario",
        "target_url",
        "total_requests",
        "completed_requests",
        "failed_requests",
        "error_rate",
        "duration_s",
        "rps",
        "output_tokens_per_sec",
        "ttft_ms",
        "itl_ms",
        "e2e_ms",
        "errors",
    ];
    for key in expected {
        assert!(object.contains_key(key), "missing report key '{key}'");
    }
    assert_eq!(object.len(), expected.len(), "unexpected extra report keys");
    for stats_key in ["ttft_ms", "itl_ms", "e2e_ms"] {
        let stats = &value[stats_key];
        if stats.is_null() {
            continue;
        }
        for key in ["count", "mean", "p50", "p95", "p99", "min", "max"] {
            assert!(
                stats.get(key).is_some_and(Value::is_number),
                "{stats_key}.{key} must be a JSON number"
            );
        }
        assert!(
            stats["count"].is_u64(),
            "{stats_key}.count must be an integer"
        );
    }
    assert!(value["errors"].is_object(), "errors must be a JSON object");
}

#[tokio::test]
async fn happy_path_measures_ttft_itl_and_e2e_through_split_frames() {
    let server = spawn_server(Arc::new(|_index, _body| (200, ok_segments(3)))).await;
    let report = run_benchmark(&scenario(2, 1), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.total_requests, 2);
    assert_eq!(report.completed_requests, 2);
    assert_eq!(report.failed_requests, 0);
    assert_eq!(report.error_rate, 0.0);
    assert!(report.errors.is_empty());
    assert!(report.duration_s > 0.0);

    let ttft = report.ttft_ms.as_ref().expect("ttft stats");
    let itl = report.itl_ms.as_ref().expect("itl stats");
    let e2e = report.e2e_ms.as_ref().expect("e2e stats");
    assert_eq!(ttft.count, 2);
    // 3 tokens -> 2 ITLs per request.
    assert_eq!(itl.count, 4);
    assert_eq!(e2e.count, 2);
    assert!(ttft.min >= 0.0);
    // Tokens are 10 ms apart on the wire, so a correct ITL cannot be ~0.
    assert!(itl.p50 > 1.0, "ITL p50 {} looks wrong", itl.p50);
    assert!(e2e.p50 >= ttft.p50);
    // Goodput: 2 completed requests within the measured wall clock.
    assert!((report.rps * report.duration_s - 2.0).abs() < 1e-9);

    let value = serde_json::to_value(&report).unwrap();
    assert_eq!(value["scenario"], "stub");
    assert_eq!(value["target_url"], server.base_url);
    assert_json_matches_benchmark_report(&report);
}

#[tokio::test]
async fn non_2xx_is_a_counted_failure_with_no_latency_samples() {
    let server = spawn_server(Arc::new(|_index, _body| (503, Vec::new()))).await;
    let report = run_benchmark(&scenario(3, 2), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.total_requests, 3);
    assert_eq!(report.completed_requests, 0);
    assert_eq!(report.failed_requests, 3);
    assert_eq!(report.error_rate, 1.0);
    assert_eq!(report.errors.get("http_503"), Some(&3));
    // Error isolation: nothing may leak into the percentiles.
    assert!(report.ttft_ms.is_none());
    assert!(report.itl_ms.is_none());
    assert!(report.e2e_ms.is_none());
    assert_eq!(report.rps, 0.0);
    assert_eq!(report.output_tokens_per_sec, 0.0);
    assert_json_matches_benchmark_report(&report);
}

#[tokio::test]
async fn truncated_stream_without_done_is_incomplete_not_success() {
    let server = spawn_server(Arc::new(|_index, _body| {
        // Two tokens, then the socket closes before `[DONE]`.
        (
            200,
            vec![token_frame("a"), token_frame("b"), finish_frame()],
        )
    }))
    .await;
    let report = run_benchmark(&scenario(2, 2), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.completed_requests, 0);
    assert_eq!(report.failed_requests, 2);
    assert_eq!(report.errors.get("incomplete_stream"), Some(&2));
    assert!(report.ttft_ms.is_none());
    assert!(report.itl_ms.is_none());
}

#[tokio::test]
async fn invalid_json_frame_fails_the_request_it_belongs_to() {
    let server = spawn_server(Arc::new(|_index, _body| {
        (200, vec![b"data: {not json}\n\n".to_vec(), done_frame()])
    }))
    .await;
    let report = run_benchmark(&scenario(1, 1), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.completed_requests, 0);
    assert_eq!(report.failed_requests, 1);
    assert_eq!(report.errors.get("invalid_json"), Some(&1));
    assert!(report.ttft_ms.is_none());
}

#[tokio::test]
async fn structurally_invalid_chunk_is_classified_as_invalid_payload() {
    let server = spawn_server(Arc::new(|_index, _body| {
        (
            200,
            vec![b"data: {\"choices\":\"nope\"}\n\n".to_vec(), done_frame()],
        )
    }))
    .await;
    let report = run_benchmark(&scenario(1, 1), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.failed_requests, 1);
    assert_eq!(report.errors.get("invalid_payload"), Some(&1));
}

#[tokio::test]
async fn goodput_rps_counts_only_completed_requests() {
    let server = spawn_server(Arc::new(|index, _body| {
        if index == 0 {
            (200, ok_segments(2))
        } else {
            (500, Vec::new())
        }
    }))
    .await;
    // max_concurrency = 1 makes the per-connection ordering deterministic.
    let report = run_benchmark(&scenario(2, 1), &server.base_url, None)
        .await
        .expect("benchmark run");

    assert_eq!(report.completed_requests, 1);
    assert_eq!(report.failed_requests, 1);
    assert_eq!(report.error_rate, 0.5);
    assert_eq!(report.errors.get("http_500"), Some(&1));
    assert!(report.duration_s > 0.0);
    // rps is completed/duration, never total/duration.
    assert!((report.rps * report.duration_s - 1.0).abs() < 1e-9);
    assert!((report.rps * report.duration_s - 2.0).abs() > 0.5);
    // The successful request still produced latency samples.
    assert_eq!(report.ttft_ms.as_ref().unwrap().count, 1);
}

#[tokio::test]
async fn request_bodies_share_the_documented_prefix() {
    let server = spawn_server(Arc::new(|_index, _body| (200, ok_segments(1)))).await;
    // 4 requests, ratio 0.5 -> the first two must share one >=64-char prefix.
    let report = run_benchmark(&scenario(4, 1), &server.base_url, None)
        .await
        .expect("benchmark run");
    assert_eq!(report.completed_requests, 4);

    let requests = server.requests.lock().expect("requests lock");
    assert_eq!(requests.len(), 4);
    let prompts: Vec<String> = requests
        .iter()
        .map(|body| {
            let value: Value = serde_json::from_slice(body).expect("request body is JSON");
            assert_eq!(value["stream"], true);
            assert_eq!(value["max_tokens"], 3);
            value["messages"][0]["content"]
                .as_str()
                .expect("prompt content")
                .to_owned()
        })
        .collect();

    assert_eq!(prompts[0][..64], prompts[1][..64]);
    assert_ne!(prompts[0][..64], prompts[2][..64]);
    assert_ne!(prompts[2][..64], prompts[3][..64]);
    for prompt in &prompts {
        assert_eq!(prompt.len(), 96);
    }
}

#[tokio::test]
async fn aggregation_of_an_empty_run_stays_schema_shaped() {
    // Defensive: the CLI never runs zero requests, but an empty record list must still
    // serialize to a valid BenchmarkReport rather than panicking on percentiles.
    let report = aggregate_report("empty", "http://target", &[], 0.0);
    assert_eq!(report.total_requests, 0);
    assert!(report.ttft_ms.is_none());
    assert_json_matches_benchmark_report(&report);
}
