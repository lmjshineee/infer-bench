//! End-to-end contract tests for `infer-bench-rs mock`.
//!
//! Every test below drives the real Hyper server over a real TCP socket, so the assertions
//! cover the properties the V1D contract actually cares about:
//!
//! * OpenAI SSE frames + `finish_reason: "stop"` + `data: [DONE]`,
//! * HTTP/1.1 keep-alive reuse (two requests, one socket),
//! * one socket flush per frame (arrival-time gaps, not just aggregate latency),
//! * `max_tokens` overriding the configured output length,
//! * explicit 4xx answers that do not poison the connection,
//! * graceful shutdown draining an in-flight stream instead of truncating it.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use infer_bench_rs::mock::{bind, serve, MockConfig};
use infer_bench_rs::runner::run_benchmark;
use infer_bench_rs::scenario::ScenarioConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

const READ_TIMEOUT: Duration = Duration::from_secs(10);

struct MockHandle {
    base_url: String,
    address: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<Result<(), String>>,
}

impl MockHandle {
    fn trigger_shutdown(&mut self) {
        if let Some(sender) = self.shutdown.take() {
            let _ = sender.send(());
        }
    }

    /// Signal shutdown and return the server task's own result (so a panic is not hidden).
    async fn shutdown(mut self) -> Result<(), String> {
        self.trigger_shutdown();
        (&mut self.task)
            .await
            .expect("the mock server task must not panic")
    }
}

impl Drop for MockHandle {
    fn drop(&mut self) {
        self.trigger_shutdown();
        self.task.abort();
    }
}

async fn spawn_mock(config: MockConfig) -> MockHandle {
    let (listener, address) = bind(&config).await.expect("bind a free port");
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        serve(listener, config, async {
            let _ = shutdown_rx.await;
        })
        .await
    });
    MockHandle {
        base_url: format!("http://{address}"),
        address,
        shutdown: Some(shutdown_tx),
        task,
    }
}

fn chat_request(max_tokens: Option<u32>, stream: bool) -> String {
    let max_tokens = max_tokens
        .map(|tokens| format!(",\"max_tokens\":{tokens}"))
        .unwrap_or_default();
    let body = format!(
        "{{\"model\":\"mock-llm\",\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}],\
         \"stream\":{stream}{max_tokens}}}"
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: mock\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: keep-alive\r\n\
         \r\n{body}",
        body.len()
    )
}

fn raw_request(method: &str, path: &str, body: &str) -> String {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: mock\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
        body.len()
    )
}

async fn connect(handle: &MockHandle) -> TcpStream {
    let stream = TcpStream::connect(handle.address).await.expect("connect");
    stream.set_nodelay(true).expect("nodelay");
    stream
}

async fn send(stream: &mut TcpStream, request: &str) {
    stream
        .write_all(request.as_bytes())
        .await
        .expect("write request");
    stream.flush().await.expect("flush request");
}

fn occurrences(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

/// Read until `done(buffer)` holds, panicking (not silently succeeding) on EOF/timeout.
async fn read_until<F>(stream: &mut TcpStream, buffer: &mut Vec<u8>, what: &str, done: F)
where
    F: Fn(&[u8]) -> bool,
{
    let mut chunk = [0u8; 8192];
    loop {
        if done(buffer) {
            return;
        }
        let read = tokio::time::timeout(READ_TIMEOUT, stream.read(&mut chunk))
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for {what}"))
            .unwrap_or_else(|error| panic!("read error while waiting for {what}: {error}"));
        if read == 0 {
            panic!(
                "connection closed before {what}; received {} bytes: {}",
                buffer.len(),
                String::from_utf8_lossy(buffer)
            );
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
}

const TOKEN_MARKER: &[u8] = b"\"delta\":{\"content\"";
const DONE_MARKER: &[u8] = b"data: [DONE]\n\n";

#[tokio::test]
async fn stream_contains_openai_frames_finish_and_done() {
    let config = MockConfig {
        output_tokens: 3,
        ttft_ms: 1.0,
        itl_ms: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    send(&mut stream, &chat_request(None, true)).await;

    let mut buffer = Vec::new();
    read_until(&mut stream, &mut buffer, "the [DONE] frame", |bytes| {
        occurrences(bytes, DONE_MARKER) > 0
    })
    .await;
    let text = String::from_utf8_lossy(&buffer).into_owned();

    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
    assert!(text.contains("content-type: text/event-stream\r\n"), "{text}");
    assert!(text.contains("cache-control: no-cache\r\n"), "{text}");
    // Keep-alive, not "connection: close".
    assert!(!text.to_ascii_lowercase().contains("connection: close"));

    assert_eq!(occurrences(&buffer, TOKEN_MARKER), 3, "{text}");
    assert!(text.contains("\"object\":\"chat.completion.chunk\""), "{text}");
    assert!(
        text.contains("\"finish_reason\":null") && text.contains("\"finish_reason\":\"stop\""),
        "{text}"
    );
    assert!(text.contains("\"delta\":{},\"finish_reason\":\"stop\""), "{text}");

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn one_connection_serves_two_requests_via_keep_alive() {
    let config = MockConfig {
        output_tokens: 2,
        ttft_ms: 1.0,
        itl_ms: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    let mut buffer = Vec::new();

    send(&mut stream, &chat_request(None, true)).await;
    read_until(&mut stream, &mut buffer, "the first [DONE]", |bytes| {
        occurrences(bytes, DONE_MARKER) >= 1
    })
    .await;

    // Same socket, no reconnect: this can only succeed if the server kept it alive.
    send(&mut stream, &chat_request(None, true)).await;
    read_until(&mut stream, &mut buffer, "the second [DONE]", |bytes| {
        occurrences(bytes, DONE_MARKER) >= 2
    })
    .await;

    assert_eq!(occurrences(&buffer, DONE_MARKER), 2);
    assert_eq!(occurrences(&buffer, TOKEN_MARKER), 4);
    assert_eq!(occurrences(&buffer, b"HTTP/1.1 200 OK"), 2);

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn max_tokens_overrides_the_configured_output_length() {
    let config = MockConfig {
        output_tokens: 5,
        ttft_ms: 1.0,
        itl_ms: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    send(&mut stream, &chat_request(Some(2), true)).await;

    let mut buffer = Vec::new();
    read_until(&mut stream, &mut buffer, "the [DONE] frame", |bytes| {
        occurrences(bytes, DONE_MARKER) > 0
    })
    .await;

    assert_eq!(occurrences(&buffer, TOKEN_MARKER), 2);
    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn frames_are_flushed_one_socket_write_per_token() {
    // Large spacing so the gap assertion is about buffering, not scheduler jitter.
    let config = MockConfig {
        output_tokens: 3,
        ttft_ms: 40.0,
        itl_ms: 30.0,
        prefix_factor: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;

    let started = Instant::now();
    send(&mut stream, &chat_request(None, true)).await;

    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut arrivals: Vec<Duration> = Vec::new();
    while occurrences(&buffer, DONE_MARKER) == 0 {
        let read = tokio::time::timeout(READ_TIMEOUT, stream.read(&mut chunk))
            .await
            .expect("timed out waiting for the stream")
            .expect("read error");
        assert_ne!(read, 0, "connection closed before [DONE]");
        buffer.extend_from_slice(&chunk[..read]);
        let seen = occurrences(&buffer, TOKEN_MARKER);
        while arrivals.len() < seen {
            arrivals.push(started.elapsed());
        }
    }

    assert_eq!(arrivals.len(), 3, "one arrival timestamp per token");
    // TTFT: the first frame must not arrive before the configured delay.
    assert!(
        arrivals[0] >= Duration::from_millis(20),
        "first token arrived after {:?}, expected >= 20ms",
        arrivals[0]
    );
    // ITL: every gap must be visible on the wire, i.e. each frame was flushed on its own.
    for (index, pair) in arrivals.windows(2).enumerate() {
        let gap = pair[1] - pair[0];
        assert!(
            gap >= Duration::from_millis(15),
            "token {index}->{} arrived {gap:?} apart; frames were buffered",
            index + 1
        );
    }

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn runner_measures_configured_ttft_and_itl_against_the_mock() {
    let config = MockConfig {
        output_tokens: 4,
        ttft_ms: 40.0,
        itl_ms: 15.0,
        prefix_factor: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let scenario = ScenarioConfig {
        name: "mock-e2e".to_owned(),
        num_requests: 1,
        max_concurrency: 1,
        max_tokens: 4,
        timeout_s: 5.0,
        ..ScenarioConfig::default()
    };

    let report = run_benchmark(&scenario, &handle.base_url, None)
        .await
        .expect("benchmark against the mock");

    assert_eq!(report.total_requests, 1);
    assert_eq!(report.completed_requests, 1);
    assert_eq!(report.failed_requests, 0, "errors: {:?}", report.errors);
    let ttft = report.ttft_ms.expect("ttft measured");
    assert!(
        ttft.p50 >= 30.0 && ttft.p50 <= 1000.0,
        "ttft p50 = {}",
        ttft.p50
    );
    let itl = report.itl_ms.expect("itl measured");
    assert_eq!(itl.count, 3);
    assert!(
        itl.mean >= 8.0 && itl.mean <= 500.0,
        "itl mean = {}",
        itl.mean
    );
    let e2e = report.e2e_ms.expect("e2e measured");
    assert!(e2e.p50 >= 55.0, "e2e p50 = {}", e2e.p50);

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn invalid_json_is_an_explicit_400_and_does_not_poison_the_connection() {
    let config = MockConfig {
        output_tokens: 1,
        ttft_ms: 1.0,
        itl_ms: 1.0,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    let mut buffer = Vec::new();

    send(&mut stream, &raw_request("POST", "/v1/chat/completions", "not json")).await;
    read_until(&mut stream, &mut buffer, "the 400 response", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
    })
    .await;
    let head = String::from_utf8_lossy(&buffer).into_owned();
    assert!(head.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{head}");
    assert!(head.contains("invalid_json"), "{head}");

    // The same connection must still work: a 4xx is not a connection error.
    send(&mut stream, &chat_request(None, true)).await;
    read_until(&mut stream, &mut buffer, "the [DONE] frame", |bytes| {
        occurrences(bytes, DONE_MARKER) > 0
    })
    .await;
    assert_eq!(occurrences(&buffer, TOKEN_MARKER), 1);

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn routing_and_method_errors_are_reported() {
    let handle = spawn_mock(MockConfig::default()).await;
    let mut stream = connect(&handle).await;
    let mut buffer = Vec::new();

    send(&mut stream, &raw_request("GET", "/v1/chat/completions", "")).await;
    read_until(&mut stream, &mut buffer, "the 405 response", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
    })
    .await;
    let head = String::from_utf8_lossy(&buffer).into_owned();
    assert!(head.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"), "{head}");
    assert!(head.contains("method_not_allowed"), "{head}");

    let mut stream = connect(&handle).await;
    let mut buffer = Vec::new();
    send(&mut stream, &raw_request("POST", "/nope", "{}")).await;
    read_until(&mut stream, &mut buffer, "the 404 response", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
    })
    .await;
    let head = String::from_utf8_lossy(&buffer).into_owned();
    assert!(head.starts_with("HTTP/1.1 404 Not Found\r\n"), "{head}");
    assert!(head.contains("not_found"), "{head}");

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn non_stream_request_gets_one_json_completion() {
    let config = MockConfig {
        output_tokens: 2,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    send(&mut stream, &chat_request(None, false)).await;

    let mut buffer = Vec::new();
    read_until(&mut stream, &mut buffer, "the JSON completion", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
            && String::from_utf8_lossy(bytes).contains("\"finish_reason\":\"stop\"")
    })
    .await;
    let text = String::from_utf8_lossy(&buffer).into_owned();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
    assert!(text.contains("content-type: application/json\r\n"), "{text}");
    assert!(text.contains("\"object\":\"chat.completion\""), "{text}");
    assert!(text.contains("\"content\":\" token0 token1\""), "{text}");

    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn shutdown_drains_an_in_flight_stream_instead_of_truncating_it() {
    let config = MockConfig {
        output_tokens: 3,
        ttft_ms: 30.0,
        itl_ms: 10.0,
        ..MockConfig::default()
    };
    let mut handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;
    send(&mut stream, &chat_request(None, true)).await;

    // Wait until the response is provably in flight, then ask the server to stop.
    let mut buffer = Vec::new();
    read_until(&mut stream, &mut buffer, "the first token", |bytes| {
        occurrences(bytes, TOKEN_MARKER) >= 1
    })
    .await;
    handle.trigger_shutdown();

    read_until(&mut stream, &mut buffer, "the full stream", |bytes| {
        occurrences(bytes, DONE_MARKER) > 0
    })
    .await;
    assert_eq!(occurrences(&buffer, TOKEN_MARKER), 3);
    handle.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn non_stream_request_honours_ttft_itl_and_prefix_cache() {
    let config = MockConfig {
        output_tokens: 3,
        ttft_ms: 40.0,
        itl_ms: 15.0,
        prefix_factor: 0.25,
        ..MockConfig::default()
    };
    let handle = spawn_mock(config).await;
    let mut stream = connect(&handle).await;

    let first_start = Instant::now();
    send(&mut stream, &chat_request(None, false)).await;
    let mut buffer = Vec::new();
    read_until(&mut stream, &mut buffer, "first non-stream completion", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
            && String::from_utf8_lossy(bytes).contains("\"finish_reason\":\"stop\"")
    })
    .await;
    let first_elapsed = first_start.elapsed();
    // 40ms + 2 * 15ms = 70ms expected on cold cache.
    assert!(
        first_elapsed >= Duration::from_millis(55),
        "cold non-stream elapsed = {first_elapsed:?}"
    );

    // Second identical prompt should hit prefix cache: 10ms + 2 * 15ms = 40ms.
    let second_start = Instant::now();
    send(&mut stream, &chat_request(None, false)).await;
    let mut buffer2 = Vec::new();
    read_until(&mut stream, &mut buffer2, "second non-stream completion", |bytes| {
        bytes.windows(4).any(|window| window == b"\r\n\r\n")
            && String::from_utf8_lossy(bytes).contains("\"finish_reason\":\"stop\"")
    })
    .await;
    let second_elapsed = second_start.elapsed();
    assert!(
        second_elapsed >= Duration::from_millis(25),
        "warm non-stream elapsed = {second_elapsed:?}"
    );

    handle.shutdown().await.expect("clean shutdown");
}
