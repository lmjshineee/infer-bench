//! Deterministic, high-concurrency OpenAI-compatible mock SSE server (`mock` subcommand).
//!
//! Contract (mirrors `infer_bench.mock_server.MockSSEServer` where it matters):
//!
//! * `POST /v1/chat/completions` with `stream = true` answers `text/event-stream`, writing
//!   one `data: {...}` frame per token, then a `finish_reason: "stop"` frame, then
//!   `data: [DONE]`. Every frame is handed to hyper as its own body frame, so hyper flushes
//!   it to the socket before the next token's `itl_ms` deadline (a buffered mock would
//!   measure ~0 ms TTFT and bogus ITL).
//! * HTTP/1.1 keep-alive is enabled (hyper's default for `http1`), which is what lets a
//!   200-way long-running load test reuse a few dozen sockets instead of exhausting the
//!   local port range.
//! * TTFT is `ttft_ms`, but a prompt whose first [`PREFIX_LEN`] characters were already
//!   seen pays `ttft_ms * prefix_factor` instead (the prefix-cache simulation).
//! * `max_tokens` (or `max_completion_tokens`) overrides the configured output length; the
//!   request is rejected with a 400 when it is not a positive integer <= 4096.
//! * Non-streaming requests get the equivalent single JSON completion, so a naive client
//!   sees a normal OpenAI-shaped answer rather than a confusing empty body.
//!
//! The server never invents measurements: a client that goes away simply stops the
//! producer (the channel send fails), and connection errors are reported once on stderr
//! instead of being silently discarded.

use std::collections::HashSet;
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Body, Frame, Incoming, SizeHint};
use hyper::header::{HeaderName, HeaderValue, CACHE_CONTROL, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use crate::runner::CHAT_COMPLETIONS_PATH;

/// Model reported when the request does not carry a usable `model` field.
const DEFAULT_MODEL: &str = "mock-llm";

/// Guard rail: an absurd `max_tokens` would keep a mock connection busy for hours.
pub const MAX_OUTPUT_TOKENS: u32 = 4096;

/// Prompt prefix length (in characters) used as the prefix-cache key.
pub const PREFIX_LEN: usize = 64;

/// Upper bound on retained prefix-cache keys, so a long fuzz run cannot grow without bound.
const MAX_PREFIX_ENTRIES: usize = 100_000;

/// Largest accepted request body; the real bodies are a few hundred bytes.
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Hard upper bound on simulated TTFT / ITL delays to prevent Duration overflow.
const MAX_LATENCY_MS: f64 = 86_400_000.0;

/// How long in-flight streams may take to finish after a shutdown signal.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

const SSE_CONTENT_TYPE: &str = "text/event-stream";

type MockBody = BoxBody<Bytes, Infallible>;

/// Configuration of the mock server (`mock` subcommand flags, defaults per V1D contract).
#[derive(Debug, Clone, PartialEq)]
pub struct MockConfig {
    pub host: String,
    pub port: u16,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub output_tokens: u32,
    pub prefix_factor: f64,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ttft_ms: 5.0,
            itl_ms: 1.0,
            output_tokens: 8,
            prefix_factor: 1.0,
        }
    }
}

impl MockConfig {
    /// Reject configurations that cannot produce a meaningful latency profile.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("ttft_ms", self.ttft_ms),
            ("itl_ms", self.itl_ms),
            ("prefix_factor", self.prefix_factor),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} must be a finite value >= 0, got {value}"));
            }
        }
        for (name, ms) in [
            ("ttft_ms", self.ttft_ms),
            ("itl_ms", self.itl_ms),
            ("ttft_ms * prefix_factor", self.ttft_ms * self.prefix_factor),
        ] {
            if !ms.is_finite()
                || ms > MAX_LATENCY_MS
                || Duration::try_from_secs_f64(ms / 1000.0).is_err()
            {
                return Err(format!(
                    "{name} exceeds maximum allowed latency ({MAX_LATENCY_MS} ms)"
                ));
            }
        }
        if self.output_tokens == 0 || self.output_tokens > MAX_OUTPUT_TOKENS {
            return Err(format!(
                "output_tokens must be in 1..={MAX_OUTPUT_TOKENS}, got {}",
                self.output_tokens
            ));
        }
        if self.host.trim().is_empty() {
            return Err("host must not be empty".to_owned());
        }
        Ok(())
    }
}

/// The URL announced on stdout once the listener is bound.
///
/// Wildcard binds are announced as `127.0.0.1` (a client cannot dial `0.0.0.0`), and an
/// IPv6 literal is bracketed so the URL stays parseable.
pub fn listening_url(host: &str, port: u16) -> String {
    let host = match host.trim() {
        "" | "0.0.0.0" | "::" | "[::]" | "[::0]" => "127.0.0.1",
        other => other,
    };
    if host.contains(':') && !host.starts_with('[') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    }
}

/// Bind the configured address, resolving `port = 0` to an OS-assigned free port.
pub async fn bind(config: &MockConfig) -> Result<(TcpListener, std::net::SocketAddr), String> {
    let listener = TcpListener::bind((config.host.as_str(), config.port))
        .await
        .map_err(|error| format!("cannot bind {}:{}: {error}", config.host, config.port))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot read the bound address: {error}"))?;
    Ok((listener, address))
}

fn is_transient_accept_error(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    if matches!(
        error.kind(),
        ErrorKind::WouldBlock
            | ErrorKind::ConnectionRefused
            | ErrorKind::ConnectionAborted
            | ErrorKind::ConnectionReset
            | ErrorKind::Interrupted
    ) {
        return true;
    }
    matches!(error.raw_os_error(), Some(23 | 24))
}

/// Serve forever, until `shutdown` resolves; then stop accepting and drain in-flight
/// connections (bounded by [`DRAIN_TIMEOUT`]).
pub async fn serve<F>(
    listener: TcpListener,
    config: MockConfig,
    shutdown: F,
) -> Result<(), String>
where
    F: std::future::Future<Output = ()>,
{
    let state = Arc::new(ServerState::new(config)?);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut connections: JoinSet<()> = JoinSet::new();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            // Prefer shutdown so a signal is never delayed behind a flood of new sockets.
            biased;
            _ = &mut shutdown => break,
            accepted = listener.accept() => {
                let (stream, _peer) = match accepted {
                    Ok(accepted) => accepted,
                    Err(error) if is_transient_accept_error(&error) => {
                        eprintln!("infer-bench-rs: warning: transient accept error: {error}");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                    // Not swallowed: a fatal accept failure is surfaced, not hidden.
                    Err(error) => return Err(format!("accept failed: {error}")),
                };
                // Latency-sensitive framing: never coalesce two SSE frames behind Nagle.
                let _ = stream.set_nodelay(true);
                let state = Arc::clone(&state);
                let mut shutdown_rx = shutdown_rx.clone();
                connections.spawn(async move {
                    let service = service_fn(move |request| {
                        handle(Arc::clone(&state), request)
                    });
                    let connection = http1::Builder::new()
                        .keep_alive(true)
                        .serve_connection(TokioIo::new(stream), service);
                    tokio::pin!(connection);
                    tokio::select! {
                        result = &mut connection => note_connection_error(result.err()),
                        _ = shutdown_rx.changed() => {
                            // Finish the in-flight response, then close the connection.
                            connection.as_mut().graceful_shutdown();
                            note_connection_error(connection.await.err());
                        }
                    }
                });
            }
        }
    }

    // The listener is dropped here: no new connections after shutdown.
    let _ = shutdown_tx.send(true);
    while !connections.is_empty() {
        match tokio::time::timeout(DRAIN_TIMEOUT, connections.join_next()).await {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_elapsed) => {
                // A stuck client must not block process exit forever.
                eprintln!(
                    "infer-bench-rs: warning: aborting {} connection(s) after a {}s drain timeout",
                    connections.len(),
                    DRAIN_TIMEOUT.as_secs()
                );
                connections.abort_all();
                while connections.join_next().await.is_some() {}
                break;
            }
        }
    }
    Ok(())
}

/// Diagnostic channel for transport-level noise (typically a client that hung up).
///
/// The taxonomy is not part of any report, so the first few *distinct* causes are echoed
/// once to stderr instead of flooding the terminal during a 600-request benchmark.
fn note_connection_error(error: Option<hyper::Error>) {
    use std::sync::OnceLock;

    const MAX_NOTES: usize = 5;
    static REPORTED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let Some(error) = error else {
        return;
    };
    let reported = REPORTED.get_or_init(|| Mutex::new(HashSet::new()));
    let mut reported = match reported.lock() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    };
    let message = error.to_string();
    if reported.len() < MAX_NOTES && reported.insert(message.clone()) {
        eprintln!("infer-bench-rs: warning: mock connection error: {message}");
    }
}

/// Per-server immutable configuration plus the shared prefix-cache state.
struct ServerState {
    config: MockConfig,
    /// Hashes of already-seen prompt prefixes (the prefix-cache keys).
    seen_prefixes: Mutex<HashSet<u64>>,
    /// Monotonic completion id source (cheaper than a UUID per request).
    next_completion: AtomicU64,
    /// `created` timestamp, constant for the lifetime of the server.
    created: u64,
}

impl ServerState {
    fn new(config: MockConfig) -> Result<Self, String> {
        config.validate()?;
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        Ok(Self {
            config,
            seen_prefixes: Mutex::new(HashSet::new()),
            next_completion: AtomicU64::new(0),
            created,
        })
    }

    fn completion_id(&self) -> String {
        format!(
            "chatcmpl-{:016x}",
            self.next_completion.fetch_add(1, Ordering::Relaxed)
        )
    }

    /// Prefix-cache simulation: a repeated prompt prefix shortens TTFT.
    ///
    /// The key is the first [`PREFIX_LEN`] characters of the flattened prompt (the whole
    /// prompt when it is shorter), so two identical short prompts legitimately hit while
    /// distinct ones never collide. An empty prompt is never cached.
    fn effective_ttft_ms(&self, prompt: &str) -> f64 {
        if prompt.is_empty() {
            return self.config.ttft_ms;
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for character in prompt.chars().take(PREFIX_LEN) {
            character.hash(&mut hasher);
        }
        let key = hasher.finish();

        let mut seen = match self.seen_prefixes.lock() {
            Ok(guard) => guard,
            Err(poison) => poison.into_inner(),
        };
        if seen.contains(&key) {
            return self.config.ttft_ms * self.config.prefix_factor;
        }
        if seen.len() < MAX_PREFIX_ENTRIES {
            seen.insert(key);
        }
        self.config.ttft_ms
    }
}

/// Response body fed one SSE frame at a time by the producer task.
///
/// Returning `Pending` from `poll_frame` while the producer sleeps is exactly what makes
/// hyper flush the frames already written: it cannot know the response length in advance
/// and uses `Transfer-Encoding: chunked`.
struct SseBody {
    rx: mpsc::Receiver<Frame<Bytes>>,
}

impl Body for SseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        self.rx.poll_recv(cx).map(|frame| frame.map(Ok))
    }

    fn is_end_stream(&self) -> bool {
        false
    }

    fn size_hint(&self) -> SizeHint {
        // Unknown length: hyper must use chunked transfer-encoding and flush per frame.
        SizeHint::default()
    }
}

// ---------------------------------------------------------------------- SSE frames

fn chunk_frame(
    id: &str,
    created: u64,
    model_json: &str,
    delta_json: &str,
    finish_reason_json: &str,
) -> Bytes {
    Bytes::from(format!(
        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\
         \"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\
         \"finish_reason\":{finish_reason_json}}}]}}\n\n"
    ))
}

/// One token frame; the content is never empty so every frame counts as exactly one token.
fn token_frame(id: &str, created: u64, model_json: &str, index: u32) -> Bytes {
    let delta = format!("{{\"content\":\" token{index}\"}}");
    chunk_frame(id, created, model_json, &delta, "null")
}

fn finish_frame(id: &str, created: u64, model_json: &str) -> Bytes {
    chunk_frame(id, created, model_json, "{}", "\"stop\"")
}

fn done_frame() -> Bytes {
    Bytes::from_static(b"data: [DONE]\n\n")
}

/// Plain text content of a non-streaming completion.
fn completion_text(output_tokens: u32) -> String {
    (0..output_tokens).map(|index| format!(" token{index}")).collect()
}

// ------------------------------------------------------------------------ requests

/// Flatten `messages[].content` (string or multimodal list) into plain prompt text, with
/// the legacy `prompt` field as a fallback -- identical to the Python mock.
fn extract_prompt(payload: &Value) -> String {
    let mut parts = String::new();
    if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
        for message in messages {
            match message.get("content") {
                Some(Value::String(text)) => parts.push_str(text),
                Some(Value::Array(items)) => {
                    for item in items {
                        if let Some(text) = item.get("text").and_then(Value::as_str) {
                            parts.push_str(text);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if parts.is_empty() {
        if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
            parts.push_str(prompt);
        }
    }
    parts
}

/// `max_tokens` / `max_completion_tokens` override the configured output length.
fn resolve_output_tokens(payload: &Value, default_tokens: u32) -> Result<u32, String> {
    let raw = match payload.get("max_tokens") {
        Some(Value::Null) | None => payload.get("max_completion_tokens"),
        Some(value) => Some(value),
    };
    let Some(raw) = raw.filter(|value| !value.is_null()) else {
        return Ok(default_tokens);
    };
    let parsed = match raw {
        Value::Number(number) => number.as_u64().or_else(|| {
            number
                .as_f64()
                .filter(|value| value.is_finite() && *value >= 0.0 && value.fract() == 0.0)
                .map(|value| value as u64)
        }),
        _ => None,
    };
    let Some(tokens) = parsed else {
        return Err("max_tokens must be a positive integer".to_owned());
    };
    if tokens == 0 || tokens > u64::from(MAX_OUTPUT_TOKENS) {
        return Err(format!(
            "max_tokens must be a positive integer <= {MAX_OUTPUT_TOKENS}"
        ));
    }
    Ok(tokens as u32)
}

fn json_error(status: StatusCode, code: &'static str, message: &str) -> Response<MockBody> {
    let payload = json!({"error": {"message": message, "type": "mock_error", "code": code}});
    json_response(status, payload)
}

fn json_response(status: StatusCode, payload: Value) -> Response<MockBody> {
    let body = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut response = Response::new(Full::new(Bytes::from(body)).boxed());
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

async fn read_json_body(request: Request<Incoming>) -> Result<Value, Response<MockBody>> {
    let limited = Limited::new(request.into_body(), MAX_BODY_BYTES);
    let collected = limited.collect().await.map_err(|error| {
        if error.is::<http_body_util::LengthLimitError>() {
            json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "body_too_large",
                &format!("request body must not exceed {MAX_BODY_BYTES} bytes"),
            )
        } else {
            // A broken body is not a size problem: classify it explicitly.
            json_error(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                &format!("cannot read request body: {error}"),
            )
        }
    })?;
    let bytes = collected.to_bytes();
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "invalid_json",
            "request body is not valid JSON",
        ));
    }
    let payload: Value = serde_json::from_slice(&bytes).map_err(|_| {
        json_error(
            StatusCode::BAD_REQUEST,
            "invalid_json",
            "request body is not valid JSON",
        )
    })?;
    if !payload.is_object() {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "invalid_json",
            "request body must be a JSON object",
        ));
    }
    Ok(payload)
}

async fn handle(
    state: Arc<ServerState>,
    request: Request<Incoming>,
) -> Result<Response<MockBody>, Infallible> {
    if request.uri().path() != CHAT_COMPLETIONS_PATH {
        return Ok(json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            &format!(
                "unknown path '{}', expected {CHAT_COMPLETIONS_PATH}",
                request.uri().path()
            ),
        ));
    }
    if request.method() != Method::POST {
        return Ok(json_error(
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "only POST is supported",
        ));
    }
    let payload = match read_json_body(request).await {
        Ok(payload) => payload,
        Err(response) => return Ok(response),
    };

    let output_tokens = match resolve_output_tokens(&payload, state.config.output_tokens) {
        Ok(tokens) => tokens,
        Err(message) => {
            return Ok(json_error(
                StatusCode::BAD_REQUEST,
                "invalid_max_tokens",
                &message,
            ))
        }
    };
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .unwrap_or(DEFAULT_MODEL)
        .to_owned();
    let model_json = match serde_json::to_string(&model) {
        Ok(model_json) => model_json,
        // Unreachable for a &str, but reported instead of silently sending a broken frame.
        Err(error) => {
            return Ok(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "encode_model",
                &format!("cannot encode model name: {error}"),
            ))
        }
    };

    let completion_id = state.completion_id();
    let created = state.created;

    let effective_ttft_ms = state.effective_ttft_ms(&extract_prompt(&payload));
    let itl_ms = state.config.itl_ms;

    if payload.get("stream").and_then(Value::as_bool) != Some(true) {
        let total_ms = effective_ttft_ms + itl_ms * (output_tokens.saturating_sub(1) as f64);
        if let Ok(delay) = Duration::try_from_secs_f64(total_ms / 1000.0) {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
        }
        let text = completion_text(output_tokens);
        return Ok(json_response(
            StatusCode::OK,
            json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": output_tokens,
                    "total_tokens": output_tokens,
                },
            }),
        ));
    }

    let (tx, rx) = mpsc::channel::<Frame<Bytes>>(1);
    tokio::spawn(async move {
        // Absolute deadlines: per-frame drift must not accumulate across tokens.
        let ttft_dur = Duration::try_from_secs_f64(effective_ttft_ms / 1000.0)
            .unwrap_or(Duration::ZERO);
        let first_due = Instant::now()
            .checked_add(ttft_dur)
            .unwrap_or_else(Instant::now);
        let itl = Duration::try_from_secs_f64(itl_ms / 1000.0).unwrap_or(Duration::ZERO);
        for index in 0..output_tokens {
            let target_due = itl
                .checked_mul(index)
                .and_then(|offset| first_due.checked_add(offset))
                .unwrap_or(first_due);
            tokio::time::sleep_until(target_due.into()).await;
            let frame = token_frame(&completion_id, created, &model_json, index);
            // A closed channel means the client went away; stop pretending to stream.
            if tx.send(Frame::data(frame)).await.is_err() {
                return;
            }
        }
        if tx
            .send(Frame::data(finish_frame(
                &completion_id,
                created,
                &model_json,
            )))
            .await
            .is_err()
        {
            return;
        }
        let _ = tx.send(Frame::data(done_frame())).await;
    });

    let mut response = Response::new(SseBody { rx }.boxed());
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(SSE_CONTENT_TYPE));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> MockConfig {
        MockConfig {
            ttft_ms: 40.0,
            itl_ms: 15.0,
            output_tokens: 3,
            prefix_factor: 0.25,
            ..MockConfig::default()
        }
    }

    fn payload(frame: &Bytes) -> Value {
        let text = std::str::from_utf8(frame).expect("utf-8 frame");
        let text = text.strip_prefix("data: ").expect("data: prefix");
        let text = text.strip_suffix("\n\n").expect("blank-line terminator");
        serde_json::from_str(text).expect("frame payload is JSON")
    }

    #[test]
    fn token_frame_matches_the_openai_chunk_contract() {
        let frame = token_frame("chatcmpl-1", 7, "\"mock-llm\"", 2);
        let text = std::str::from_utf8(&frame).unwrap();
        assert!(text.starts_with("data: {"), "{text}");
        assert!(text.ends_with("\n\n"), "{text}");

        let value = payload(&frame);
        assert_eq!(value["id"], "chatcmpl-1");
        assert_eq!(value["object"], "chat.completion.chunk");
        assert_eq!(value["created"], 7);
        assert_eq!(value["model"], "mock-llm");
        assert_eq!(value["choices"][0]["index"], 0);
        assert_eq!(value["choices"][0]["delta"]["content"], " token2");
        assert!(value["choices"][0]["finish_reason"].is_null());
        // No stray whitespace from the line continuation in the frame builder.
        assert!(
            text.contains("\"created\":7,\"model\":\"mock-llm\",\"choices\""),
            "{text}"
        );
    }

    #[test]
    fn finish_and_done_frames_terminate_the_stream() {
        let value = payload(&finish_frame("chatcmpl-2", 9, "\"mock-llm\""));
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["choices"][0]["delta"], json!({}));
        assert_eq!(&done_frame()[..], b"data: [DONE]\n\n");
    }

    #[test]
    fn token_frames_are_never_empty_content() {
        for index in 0..4 {
            let value = payload(&token_frame("id", 0, "\"m\"", index));
            let content = value["choices"][0]["delta"]["content"].as_str().unwrap();
            assert!(!content.is_empty());
        }
    }

    #[test]
    fn model_names_are_json_escaped() {
        let model_json = serde_json::to_string("weird \"model\"\\\n").unwrap();
        let value = payload(&token_frame("id", 0, &model_json, 0));
        assert_eq!(value["model"], "weird \"model\"\\\n");
    }

    #[test]
    fn max_tokens_overrides_the_configured_length() {
        let base = json!({"messages": []});
        assert_eq!(resolve_output_tokens(&base, 8), Ok(8));
        assert_eq!(
            resolve_output_tokens(&json!({"max_tokens": 2}), 8),
            Ok(2)
        );
        assert_eq!(
            resolve_output_tokens(&json!({"max_completion_tokens": 5}), 8),
            Ok(5)
        );
        // Integral floats are accepted like the Python mock; `null` falls back; `true` never does.
        assert_eq!(resolve_output_tokens(&json!({"max_tokens": 4.0}), 8), Ok(4));
        assert_eq!(resolve_output_tokens(&json!({"max_tokens": null}), 8), Ok(8));
        assert_eq!(
            resolve_output_tokens(&json!({"max_tokens": null, "max_completion_tokens": 3}), 8),
            Ok(3)
        );
        for bad in [
            json!({"max_tokens": 0}),
            json!({"max_tokens": -1}),
            json!({"max_tokens": 4.5}),
            json!({"max_tokens": true}),
            json!({"max_tokens": "8"}),
            json!({"max_tokens": MAX_OUTPUT_TOKENS + 1}),
        ] {
            assert!(
                resolve_output_tokens(&bad, 8).is_err(),
                "should be rejected: {bad}"
            );
        }
    }

    #[test]
    fn prompt_flattening_supports_strings_and_multimodal_parts() {
        let payload = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": " world"}]},
                {"role": "user", "content": 42},
            ]
        });
        assert_eq!(extract_prompt(&payload), "syshello world");
        // Legacy `prompt` is only a fallback when no message carried text.
        assert_eq!(extract_prompt(&json!({"prompt": "p"})), "p");
        assert_eq!(
            extract_prompt(&json!({"prompt": "p", "messages": [{"content": "m"}]})),
            "m"
        );
        assert_eq!(extract_prompt(&json!({})), "");
    }

    #[test]
    fn repeated_prefix_accelerates_ttft_and_distinct_prefixes_do_not() {
        let state = ServerState::new(config()).unwrap();
        let prefix = "a".repeat(PREFIX_LEN);
        let first = format!("{prefix}-one");
        let second = format!("{prefix}-two");
        let other = "b".repeat(PREFIX_LEN);

        assert_eq!(state.effective_ttft_ms(&first), 40.0);
        assert_eq!(state.effective_ttft_ms(&second), 10.0);
        assert_eq!(state.effective_ttft_ms(&other), 40.0);
        // A shorter prompt is its own key: identical short prompts hit, distinct ones miss.
        assert_eq!(state.effective_ttft_ms("hi"), 40.0);
        assert_eq!(state.effective_ttft_ms("hi"), 10.0);
        assert_eq!(state.effective_ttft_ms("ho"), 40.0);
        // Empty prompts are never cached.
        assert_eq!(state.effective_ttft_ms(""), 40.0);
        assert_eq!(state.effective_ttft_ms(""), 40.0);
    }

    #[test]
    fn prefix_factor_of_one_keeps_ttft_unchanged() {
        let state = ServerState::new(MockConfig {
            prefix_factor: 1.0,
            ..config()
        })
        .unwrap();
        assert_eq!(state.effective_ttft_ms("same prompt"), 40.0);
        assert_eq!(state.effective_ttft_ms("same prompt"), 40.0);
    }

    #[test]
    fn completion_ids_are_unique() {
        let state = ServerState::new(config()).unwrap();
        assert_ne!(state.completion_id(), state.completion_id());
    }

    #[test]
    fn listening_url_normalises_wildcards_and_ipv6() {
        assert_eq!(listening_url("127.0.0.1", 8080), "http://127.0.0.1:8080");
        assert_eq!(listening_url("0.0.0.0", 12), "http://127.0.0.1:12");
        assert_eq!(listening_url("::", 12), "http://127.0.0.1:12");
        assert_eq!(listening_url("::1", 12), "http://[::1]:12");
        assert_eq!(listening_url("localhost", 0), "http://localhost:0");
    }

    #[test]
    fn config_validation_rejects_impossible_values() {
        assert!(config().validate().is_ok());
        for mutate in [
            |c: &mut MockConfig| c.ttft_ms = -1.0,
            |c: &mut MockConfig| c.ttft_ms = 1e30,
            |c: &mut MockConfig| c.itl_ms = f64::NAN,
            |c: &mut MockConfig| c.prefix_factor = f64::INFINITY,
            |c: &mut MockConfig| c.output_tokens = 0,
            |c: &mut MockConfig| c.output_tokens = MAX_OUTPUT_TOKENS + 1,
            |c: &mut MockConfig| c.host = "  ".to_owned(),
        ] {
            let mut invalid = config();
            mutate(&mut invalid);
            assert!(invalid.validate().is_err(), "should be invalid: {invalid:?}");
        }
    }

    #[test]
    fn completion_text_has_one_non_empty_token_per_index() {
        let text = completion_text(3);
        assert_eq!(text.split(' ').filter(|part| !part.is_empty()).count(), 3);
        assert_eq!(text, " token0 token1 token2");
    }
}
