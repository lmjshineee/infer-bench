//! Concurrent Tokio load runner for OpenAI-compatible SSE chat completions.
//!
//! Measurement contract (mirrors `infer_bench.runner` and SPEC §5):
//!
//! * `started` is read immediately *after* the concurrency permit is acquired and right
//!   before the request is handed to the client, so queueing behind `max_concurrency` is
//!   excluded from every latency.
//! * TTFT is the first chunk with non-empty `choices[0].delta.content`.
//! * ITL is the gap between two consecutive tokens of the same request.
//! * E2E is the moment the `data: [DONE]` frame arrives.
//! * Only a stream that reached `[DONE]` is `ok = true`. Non-2xx, timeout, a stream that
//!   ends early and malformed frames are all counted failures with an `error_type`, and
//!   never contribute latency samples.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::header::{HeaderName, HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use hyper::{Method, Request, Uri};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::TokioExecutor;
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::metrics::{aggregate_report, RequestRecord};
use crate::report::BenchmarkReport;
use crate::scenario::{generate_prompts, generate_warmup_prompts, ScenarioConfig, MAX_TIMEOUT_SECS};
use crate::sse::{extract_content, extract_usage_completion_tokens, SseDecoder, DONE_SENTINEL};

/// Path appended to the target base URL.
pub const CHAT_COMPLETIONS_PATH: &str = "/v1/chat/completions";

/// How long an idle pooled connection is kept before it is closed.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);

/// Upper bound for establishing a TCP (and TLS) connection.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

type HttpsClient = Client<HttpsConnector<HttpConnector>, Full<Bytes>>;

/// A run could not be started or could not produce a report.
#[derive(Debug)]
pub enum RunnerError {
    /// The scenario violates a documented invariant.
    Config(String),
    /// `--target` is not a usable http(s) base URL.
    InvalidTarget(String),
    /// `--api-key` cannot be used as an HTTP header value.
    InvalidApiKey(String),
    /// An `extra_headers` entry is not a valid HTTP header name/value.
    InvalidHeader(String),
    /// The HTTP client could not be constructed.
    Client(String),
    /// Writing a request body failed.
    Body(String),
}

impl std::fmt::Display for RunnerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunnerError::Config(message) => write!(f, "{message}"),
            RunnerError::InvalidTarget(message) => write!(f, "invalid target URL: {message}"),
            RunnerError::InvalidApiKey(message) => write!(f, "invalid api key: {message}"),
            RunnerError::InvalidHeader(message) => write!(f, "invalid extra header: {message}"),
            RunnerError::Client(message) => write!(f, "cannot build HTTP client: {message}"),
            RunnerError::Body(message) => write!(f, "cannot encode request body: {message}"),
        }
    }
}

impl std::error::Error for RunnerError {}

/// Join the target base URL with the chat-completions path the same way the Python runner
/// does (`target_url.rstrip("/") + "/v1/chat/completions"`).
pub fn chat_completions_url(target_url: &str) -> String {
    format!(
        "{}{}",
        target_url.trim_end_matches('/'),
        CHAT_COMPLETIONS_PATH
    )
}

/// Everything needed to build one request, assembled once per run.
#[derive(Debug)]
struct RequestPlan {
    /// Cloned per request, so method/URI/headers are validated exactly once.
    template: Request<()>,
    model_json: String,
    max_tokens_json: String,
    /// `,"stream_options":{"include_usage":true}` when `include_usage` is set, else empty.
    stream_options_json: &'static str,
}

impl RequestPlan {
    fn new(
        scenario: &ScenarioConfig,
        uri: &Uri,
        api_key: Option<&str>,
    ) -> Result<Self, RunnerError> {
        // Validate every extra header before building anything: an unusable header must
        // surface as a config error, never as a per-request failure or a panic.
        crate::scenario::validate_extra_headers(&scenario.extra_headers)
            .map_err(|error| RunnerError::Config(error.to_string()))?;
        let mut extra: Vec<(HeaderName, HeaderValue)> =
            Vec::with_capacity(scenario.extra_headers.len());
        for (name, value) in &scenario.extra_headers {
            let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|error| {
                RunnerError::InvalidHeader(format!("name {name:?}: {error}"))
            })?;
            let header_value = HeaderValue::from_str(value).map_err(|error| {
                RunnerError::InvalidHeader(format!("value for {name:?}: {error}"))
            })?;
            extra.push((header_name, header_value));
        }

        let api_key = api_key.filter(|key| !key.is_empty());
        let has_content_type = extra.iter().any(|(name, _)| name == CONTENT_TYPE);
        let has_accept = extra.iter().any(|(name, _)| name == ACCEPT);

        let mut builder = Request::builder().method(Method::POST).uri(uri.clone());
        if !has_content_type {
            builder = builder.header(CONTENT_TYPE, "application/json");
        }
        if !has_accept {
            builder = builder.header(ACCEPT, "text/event-stream");
        }
        // SPEC §8.3: extra headers apply to every warm-up and measured request, but an
        // explicit `--api-key` wins over any case variant of `Authorization`.
        for (name, value) in extra {
            if api_key.is_some() && name == AUTHORIZATION {
                continue;
            }
            builder = builder.header(name, value);
        }
        if let Some(api_key) = api_key {
            if api_key.contains('\r') || api_key.contains('\n') || api_key.contains('\0') {
                return Err(RunnerError::InvalidApiKey(
                    "api_key must not contain CR, LF, or NUL characters".to_owned(),
                ));
            }
            let value = format!("Bearer {api_key}");
            // Reject a non-header-safe key up front instead of failing every request.
            HeaderValue::from_str(&value)
                .map_err(|error| RunnerError::InvalidApiKey(error.to_string()))?;
            builder = builder.header(AUTHORIZATION, value);
        }
        let template = builder
            .body(())
            .map_err(|error| RunnerError::InvalidTarget(error.to_string()))?;
        let model_json = serde_json::to_string(&scenario.model)
            .map_err(|error| RunnerError::Body(error.to_string()))?;
        Ok(Self {
            template,
            model_json,
            max_tokens_json: scenario.max_tokens.to_string(),
            stream_options_json: if scenario.include_usage {
                ",\"stream_options\":{\"include_usage\":true}"
            } else {
                ""
            },
        })
    }

    /// Serialize one OpenAI-compatible streaming chat-completions body.
    ///
    /// Built by hand (only the prompt needs JSON escaping) to keep the hot path free of a
    /// per-request `serde_json::Value` tree.
    fn body(&self, prompt: &str) -> Result<Bytes, RunnerError> {
        let prompt_json =
            serde_json::to_string(prompt).map_err(|error| RunnerError::Body(error.to_string()))?;
        let mut body = String::with_capacity(
            prompt_json.len()
                + self.model_json.len()
                + self.max_tokens_json.len()
                + self.stream_options_json.len()
                + 64,
        );
        body.push_str("{\"model\":");
        body.push_str(&self.model_json);
        body.push_str(",\"messages\":[{\"role\":\"user\",\"content\":");
        body.push_str(&prompt_json);
        body.push_str("}],\"stream\":true,\"max_tokens\":");
        body.push_str(&self.max_tokens_json);
        body.push_str(self.stream_options_json);
        body.push('}');
        Ok(Bytes::from(body))
    }

    fn build(&self, prompt: &str) -> Result<Request<Full<Bytes>>, RunnerError> {
        let body = Full::new(self.body(prompt)?);
        Ok(Request::from_parts(
            self.template.clone().into_parts().0,
            body,
        ))
    }
}

fn build_client(pool_max_idle_per_host: usize) -> Result<HttpsClient, RunnerError> {
    let mut http = HttpConnector::new();
    // `HttpsConnector` decides the scheme; the inner connector must not reject `https`.
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_connect_timeout(Some(CONNECT_TIMEOUT));
    let https = HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .wrap_connector(http);
    Ok(Client::builder(TokioExecutor::new())
        .pool_max_idle_per_host(pool_max_idle_per_host)
        .pool_idle_timeout(POOL_IDLE_TIMEOUT)
        .build(https))
}

fn validate(scenario: &ScenarioConfig) -> Result<(), RunnerError> {
    if scenario.num_requests == 0 {
        return Err(RunnerError::Config(
            "num_requests must be > 0, got 0".to_owned(),
        ));
    }
    if scenario.max_concurrency == 0 {
        return Err(RunnerError::Config(
            "max_concurrency must be > 0, got 0".to_owned(),
        ));
    }
    if let Some(rate) = scenario.arrival_rate_rps {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(RunnerError::Config(format!(
                "arrival_rate_rps must be > 0 when set, got {rate}"
            )));
        }
        let max_offset = (scenario.num_requests.saturating_sub(1) as f64) / rate;
        if !max_offset.is_finite()
            || max_offset > MAX_TIMEOUT_SECS
            || Duration::try_from_secs_f64(max_offset).is_err()
        {
            return Err(RunnerError::Config(format!(
                "arrival_rate_rps {rate} produces an out-of-range schedule"
            )));
        }
    }
    if !scenario.timeout_s.is_finite()
        || scenario.timeout_s <= 0.0
        || scenario.timeout_s > MAX_TIMEOUT_SECS
        || Duration::try_from_secs_f64(scenario.timeout_s).is_err()
    {
        return Err(RunnerError::Config(format!(
            "timeout_s must be a finite number in (0, {MAX_TIMEOUT_SECS}], got {}",
            scenario.timeout_s
        )));
    }
    Ok(())
}

/// Load-test `target_url` according to `scenario` and aggregate a report.
pub async fn run_benchmark(
    scenario: &ScenarioConfig,
    target_url: &str,
    api_key: Option<&str>,
) -> Result<BenchmarkReport, RunnerError> {
    validate(scenario)?;

    let url = chat_completions_url(target_url);
    let uri: Uri = url.parse().map_err(|error: hyper::http::uri::InvalidUri| {
        RunnerError::InvalidTarget(format!("{url}: {error}"))
    })?;
    match uri.scheme_str() {
        Some("http") | Some("https") => {}
        Some(other) => {
            return Err(RunnerError::InvalidTarget(format!(
                "unsupported scheme '{other}' (expected http or https)"
            )))
        }
        None => return Err(RunnerError::InvalidTarget(format!("{url} is not absolute"))),
    }
    if uri.authority().is_none() {
        return Err(RunnerError::InvalidTarget(format!("{url} has no host")));
    }

    let plan = RequestPlan::new(scenario, &uri, api_key)?;
    let client = build_client(scenario.max_concurrency)?;
    let plan = Arc::new(plan);
    let scenario = Arc::new(scenario.clone());
    let prompts = generate_prompts(&scenario);
    let warmup_prompts = generate_warmup_prompts(&scenario);
    let semaphore = Arc::new(Semaphore::new(scenario.max_concurrency));

    // SPEC §8.3: every warm-up request runs (bounded by `max_concurrency`) before the
    // measured clock starts, and its outcome, latency and errors are discarded completely.
    if !warmup_prompts.is_empty() {
        let mut warmup_handles = Vec::with_capacity(warmup_prompts.len());
        for prompt in warmup_prompts {
            let client = client.clone();
            let plan = Arc::clone(&plan);
            let scenario = Arc::clone(&scenario);
            let semaphore = Arc::clone(&semaphore);
            warmup_handles.push(tokio::spawn(async move {
                let Ok(_permit) = semaphore.acquire_owned().await else {
                    return;
                };
                if let Ok(request) = plan.build(&prompt) {
                    // The record is deliberately dropped: warm-up never enters the report.
                    let _ = stream_once(&client, request, &scenario).await;
                }
            }));
        }
        for handle in warmup_handles {
            // A panicked warm-up task must not poison the benchmark; it is simply ignored.
            let _ = handle.await;
        }
    }

    let started = Instant::now();
    let mut handles = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.into_iter().enumerate() {
        if let Some(rate) = scenario.arrival_rate_rps {
            // Open-loop pacing: request i is dispatched at i / rps seconds after start.
            // Sleeping here (not in the worker) keeps the schedule accurate even while the
            // semaphore is saturated.
            if let Some(due) = Duration::try_from_secs_f64(index as f64 / rate)
                .ok()
                .and_then(|offset| started.checked_add(offset))
            {
                let now = Instant::now();
                if due > now {
                    tokio::time::sleep(due - now).await;
                }
            }
        }
        let client = client.clone();
        let plan = Arc::clone(&plan);
        let scenario = Arc::clone(&scenario);
        let semaphore = Arc::clone(&semaphore);
        handles.push(tokio::spawn(async move {
            // The semaphore is the only concurrency limit; this is the queue.
            let permit = match semaphore.acquire_owned().await {
                Ok(permit) => permit,
                Err(_) => return RequestRecord::failure("client_error", None),
            };
            let record = match plan.build(&prompt) {
                Ok(request) => stream_once(&client, request, &scenario).await,
                Err(error) => RequestRecord::failure(
                    match error {
                        RunnerError::InvalidApiKey(_) => "invalid_api_key",
                        _ => "client_error",
                    },
                    None,
                ),
            };
            drop(permit);
            record
        }));
    }

    let mut records = Vec::with_capacity(handles.len());
    for handle in handles {
        match handle.await {
            Ok(record) => records.push(record),
            // A panicked worker must still be counted, never silently dropped.
            Err(_) => records.push(RequestRecord::failure("task_panic", None)),
        }
    }
    let duration_s = started.elapsed().as_secs_f64();

    Ok(aggregate_report(
        &scenario.name,
        target_url,
        &records,
        duration_s,
    ))
}

/// Issue one streaming request under its own total timeout and measure it.
async fn stream_once(
    client: &HttpsClient,
    request: Request<Full<Bytes>>,
    scenario: &ScenarioConfig,
) -> RequestRecord {
    // Read the clock as late as possible: nothing above this line may leak into TTFT.
    let started = Instant::now();
    let timeout = Duration::try_from_secs_f64(scenario.timeout_s)
        .unwrap_or_else(|_| Duration::from_secs(86_400 * 365));
    match tokio::time::timeout(timeout, drive(client, request, started)).await {
        Ok(record) => record,
        Err(_elapsed) => RequestRecord::failure("timeout", None),
    }
}

/// Diagnostic-only channel for transport errors.
///
/// The report schema (`errors: dict[str, int]`) has no room for free-form messages, and
/// folding the message into `error_type` would explode the error-key cardinality. So the
/// taxonomy stays stable (`client_error` / `incomplete_stream` / ...) and the first few
/// *distinct* causes are echoed once to stderr instead of being lost.
fn note_transport_error(message: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    const MAX_NOTES: usize = 5;
    static REPORTED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let reported = REPORTED.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(mut reported) = reported.lock() {
        if reported.len() < MAX_NOTES && reported.insert(message.to_owned()) {
            eprintln!("infer-bench-rs: warning: transport error: {message}");
        }
    }
}

/// Send the request and consume the SSE stream, classifying every failure explicitly.
async fn drive(
    client: &HttpsClient,
    request: Request<Full<Bytes>>,
    started: Instant,
) -> RequestRecord {
    let response = match client.request(request).await {
        Ok(response) => response,
        // No status yet: a transport failure before the first body byte.
        Err(error) => {
            note_transport_error(&error.to_string());
            return RequestRecord::failure("client_error", None);
        }
    };

    let status = response.status();
    let code = status.as_u16();
    if !status.is_success() {
        // SPEC §5: non-2xx is a counted failure, never a measurement.
        return RequestRecord::failure(format!("http_{code}"), Some(code));
    }

    let mut decoder = SseDecoder::new();
    let mut body = response.into_body();
    let mut saw_body = false;
    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut itl_ms: Vec<f64> = Vec::new();
    let mut delta_tokens: u64 = 0;
    let mut usage_completion_tokens: Option<u64> = None;
    let mut done_at: Option<Instant> = None;

    while done_at.is_none() {
        let frame = match body.frame().await {
            Some(Ok(frame)) => frame,
            Some(Err(error)) => {
                note_transport_error(&error.to_string());
                let error_type = if saw_body {
                    "incomplete_stream"
                } else {
                    "client_error"
                };
                return RequestRecord::failure(error_type, Some(code));
            }
            None => break,
        };
        let Ok(data) = frame.into_data() else {
            // Trailers carry no token payload.
            continue;
        };
        if data.is_empty() {
            continue;
        }
        saw_body = true;

        let payloads = match decoder.try_feed(&data) {
            Ok(payloads) => payloads,
            Err(_) => return RequestRecord::failure("invalid_payload", Some(code)),
        };
        for payload in payloads {
            if payload == DONE_SENTINEL {
                done_at = Some(Instant::now());
                break;
            }
            let value: Value = match serde_json::from_str(&payload) {
                Ok(value) => value,
                Err(_) => return RequestRecord::failure("invalid_json", Some(code)),
            };
            let has_token = match extract_content(&value) {
                Ok(content) => content.is_some(),
                Err(_) => return RequestRecord::failure("invalid_payload", Some(code)),
            };
            // SPEC §8.3: `usage` is validated on every valid JSON frame (including
            // usage-only frames) and the last legal `completion_tokens` wins.
            let frame_usage = match extract_usage_completion_tokens(&value) {
                Ok(usage) => usage,
                Err(_) => return RequestRecord::failure("invalid_payload", Some(code)),
            };
            if let Some(tokens) = frame_usage {
                usage_completion_tokens = Some(tokens);
            }
            if !has_token {
                // Finish frame, empty delta or usage-only frame: no token sample.
                continue;
            }
            let now = Instant::now();
            if first_token_at.is_none() {
                first_token_at = Some(now);
            } else if let Some(previous) = last_token_at {
                itl_ms.push((now - previous).as_secs_f64() * 1000.0);
            }
            last_token_at = Some(now);
            delta_tokens += 1;
        }
    }

    let Some(done_at) = done_at else {
        // EOF (or an unterminated trailing frame) before `[DONE]`: truncated stream.
        return RequestRecord::failure("incomplete_stream", Some(code));
    };

    // SPEC §8.3: a legal `usage.completion_tokens` replaces the delta-chunk count.
    let output_tokens = usage_completion_tokens.unwrap_or(delta_tokens);
    RequestRecord::success(
        first_token_at.map(|first| (first - started).as_secs_f64() * 1000.0),
        itl_ms,
        (done_at - started).as_secs_f64() * 1000.0,
        output_tokens,
        Some(code),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scenario() -> ScenarioConfig {
        ScenarioConfig {
            name: "unit".to_owned(),
            model: "mock-llm".to_owned(),
            num_requests: 4,
            max_concurrency: 2,
            ..ScenarioConfig::default()
        }
    }

    #[test]
    fn url_join_matches_python_rstrip_behaviour() {
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080//"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.example.com/openai"),
            "https://api.example.com/openai/v1/chat/completions"
        );
    }

    #[test]
    fn request_body_is_valid_chat_completions_json() {
        let scenario = scenario();
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let plan = RequestPlan::new(&scenario, &uri, None).unwrap();
        // A prompt with quotes/backslashes/newlines must be escaped, not truncated.
        let prompt = "he said \"hi\"\\\n\u{4f60}\u{597d}";
        let body = plan.body(prompt).unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["model"], "mock-llm");
        assert_eq!(value["stream"], true);
        assert_eq!(value["max_tokens"], 8);
        assert_eq!(value["messages"][0]["role"], "user");
        assert_eq!(value["messages"][0]["content"], prompt);
    }

    #[test]
    fn api_key_becomes_a_bearer_header() {
        let scenario = scenario();
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let plan = RequestPlan::new(&scenario, &uri, Some("sk-test")).unwrap();
        let template = plan.template;
        assert_eq!(
            template.headers().get(AUTHORIZATION).unwrap(),
            "Bearer sk-test"
        );
        assert_eq!(template.method(), Method::POST);
        assert_eq!(template.uri().path(), "/v1/chat/completions");
    }

    #[test]
    fn invalid_api_key_is_rejected_up_front() {
        let scenario = scenario();
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let error = RequestPlan::new(&scenario, &uri, Some("bad\r\nkey")).unwrap_err();
        assert!(matches!(error, RunnerError::InvalidApiKey(_)), "{error}");
    }

    #[test]
    fn include_usage_controls_the_stream_options_field() {
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let mut with_usage = scenario();
        with_usage.include_usage = true;
        let plan = RequestPlan::new(&with_usage, &uri, None).unwrap();
        let value: Value = serde_json::from_slice(&plan.body("hi").unwrap()).unwrap();
        assert_eq!(value["stream_options"], serde_json::json!({"include_usage": true}));

        let without_usage = scenario();
        assert!(!without_usage.include_usage);
        let plan = RequestPlan::new(&without_usage, &uri, None).unwrap();
        let value: Value = serde_json::from_slice(&plan.body("hi").unwrap()).unwrap();
        assert!(value.get("stream_options").is_none());
    }

    #[test]
    fn extra_headers_are_attached_and_api_key_overrides_authorization() {
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let mut with_headers = scenario();
        with_headers.extra_headers.insert("X-Tenant-Id".to_owned(), "bench-v3".to_owned());
        with_headers
            .extra_headers
            .insert("aUtHoRiZaTiOn".to_owned(), "Bearer stale".to_owned());

        // Without --api-key the configured Authorization header is kept verbatim.
        let plan = RequestPlan::new(&with_headers, &uri, None).unwrap();
        assert_eq!(
            plan.template.headers().get(AUTHORIZATION).unwrap(),
            "Bearer stale"
        );
        assert_eq!(
            plan.template.headers().get("x-tenant-id").unwrap(),
            "bench-v3"
        );

        // With --api-key it wins regardless of the configured header's casing.
        let plan = RequestPlan::new(&with_headers, &uri, Some("sk-live")).unwrap();
        let auth: Vec<&HeaderValue> = plan.template.headers().get_all(AUTHORIZATION).iter().collect();
        assert_eq!(auth.len(), 1, "expected exactly one Authorization header");
        assert_eq!(auth[0], "Bearer sk-live");
        assert_eq!(
            plan.template.headers().get("x-tenant-id").unwrap(),
            "bench-v3"
        );
    }

    #[test]
    fn invalid_extra_headers_are_rejected_at_plan_time() {
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let mut bad_name = scenario();
        bad_name.extra_headers.insert("X Bad Name".to_owned(), "v".to_owned());
        let error = RequestPlan::new(&bad_name, &uri, None).unwrap_err();
        assert!(matches!(error, RunnerError::InvalidHeader(_)), "{error}");

        let mut bad_crlf = scenario();
        bad_crlf
            .extra_headers
            .insert("X-Test".to_owned(), "v\r\nX-Injected: 1".to_owned());
        let error = RequestPlan::new(&bad_crlf, &uri, None).unwrap_err();
        assert!(matches!(error, RunnerError::Config(_)), "{error}");

        let mut junk_value = scenario();
        junk_value
            .extra_headers
            .insert("X-Test".to_owned(), "bad\u{7f}value".to_owned());
        let error = RequestPlan::new(&junk_value, &uri, None).unwrap_err();
        assert!(matches!(error, RunnerError::InvalidHeader(_)), "{error}");
    }

    #[test]
    fn runner_validation_rejects_impossible_configs() {
        let mut bad = scenario();
        bad.num_requests = 0;
        assert!(validate(&bad).is_err());
        let mut bad = scenario();
        bad.max_concurrency = 0;
        assert!(validate(&bad).is_err());
        let mut bad = scenario();
        bad.arrival_rate_rps = Some(0.0);
        assert!(validate(&bad).is_err());
        let mut bad = scenario();
        bad.timeout_s = f64::NAN;
        assert!(validate(&bad).is_err());
        let mut extreme_timeout = scenario();
        extreme_timeout.timeout_s = 1e30;
        assert!(validate(&extreme_timeout).is_err());
        let mut extreme_rate = scenario();
        extreme_rate.arrival_rate_rps = Some(1e-300);
        assert!(validate(&extreme_rate).is_err());
        assert!(validate(&scenario()).is_ok());

        // Empty api_key is treated as absent, and Content-Type / Accept in extra_headers replace defaults.
        let uri: Uri = "http://127.0.0.1:1/v1/chat/completions".parse().unwrap();
        let mut custom = scenario();
        custom.extra_headers.insert("content-type".to_owned(), "application/custom".to_owned());
        let plan = RequestPlan::new(&custom, &uri, Some("")).unwrap();
        assert!(plan.template.headers().get(AUTHORIZATION).is_none());
        let cts: Vec<&HeaderValue> = plan.template.headers().get_all(CONTENT_TYPE).iter().collect();
        assert_eq!(cts.len(), 1);
        assert_eq!(cts[0], "application/custom");
    }

    #[tokio::test]
    async fn unsupported_scheme_and_relative_targets_are_rejected() {
        let scenario = scenario();
        for target in ["ftp://example.com", "example.com:8080", "http://"] {
            let error = run_benchmark(&scenario, target, None).await.unwrap_err();
            assert!(matches!(error, RunnerError::InvalidTarget(_)), "{error}");
        }
    }
}
