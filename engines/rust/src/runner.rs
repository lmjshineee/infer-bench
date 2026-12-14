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
use hyper::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use hyper::{Method, Request, Uri};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::TokioExecutor;
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::metrics::{aggregate_report, RequestRecord};
use crate::report::BenchmarkReport;
use crate::scenario::{generate_prompts, ScenarioConfig};
use crate::sse::{extract_content, SseDecoder, DONE_SENTINEL};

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
}

impl RequestPlan {
    fn new(
        scenario: &ScenarioConfig,
        uri: &Uri,
        api_key: Option<&str>,
    ) -> Result<Self, RunnerError> {
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(uri.clone())
            .header(CONTENT_TYPE, "application/json")
            .header(ACCEPT, "text/event-stream");
        if let Some(api_key) = api_key {
            let value = format!("Bearer {api_key}");
            // Reject a non-header-safe key up front instead of failing every request.
            hyper::header::HeaderValue::from_str(&value)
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
            prompt_json.len() + self.model_json.len() + self.max_tokens_json.len() + 64,
        );
        body.push_str("{\"model\":");
        body.push_str(&self.model_json);
        body.push_str(",\"messages\":[{\"role\":\"user\",\"content\":");
        body.push_str(&prompt_json);
        body.push_str("}],\"stream\":true,\"max_tokens\":");
        body.push_str(&self.max_tokens_json);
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
    }
    if !scenario.timeout_s.is_finite() || scenario.timeout_s <= 0.0 {
        return Err(RunnerError::Config(format!(
            "timeout_s must be > 0, got {}",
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
    let semaphore = Arc::new(Semaphore::new(scenario.max_concurrency));

    let started = Instant::now();
    let mut handles = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.into_iter().enumerate() {
        if let Some(rate) = scenario.arrival_rate_rps {
            // Open-loop pacing: request i is dispatched at i / rps seconds after start.
            // Sleeping here (not in the worker) keeps the schedule accurate even while the
            // semaphore is saturated.
            let due = started + Duration::from_secs_f64(index as f64 / rate);
            let now = Instant::now();
            if due > now {
                tokio::time::sleep(due - now).await;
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
    let timeout = Duration::from_secs_f64(scenario.timeout_s);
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
    let mut output_tokens: u64 = 0;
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

        for payload in decoder.feed(&data) {
            if payload == DONE_SENTINEL {
                done_at = Some(Instant::now());
                break;
            }
            let has_token = match serde_json::from_str::<Value>(&payload) {
                Ok(value) => match extract_content(&value) {
                    Ok(content) => content.is_some(),
                    Err(_) => return RequestRecord::failure("invalid_payload", Some(code)),
                },
                Err(_) => return RequestRecord::failure("invalid_json", Some(code)),
            };
            if !has_token {
                // Finish frame, empty delta or usage-only frame: no token.
                continue;
            }
            let now = Instant::now();
            if first_token_at.is_none() {
                first_token_at = Some(now);
            } else if let Some(previous) = last_token_at {
                itl_ms.push((now - previous).as_secs_f64() * 1000.0);
            }
            last_token_at = Some(now);
            output_tokens += 1;
        }
    }

    let Some(done_at) = done_at else {
        // EOF (or an unterminated trailing frame) before `[DONE]`: truncated stream.
        return RequestRecord::failure("incomplete_stream", Some(code));
    };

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
        assert!(validate(&scenario()).is_ok());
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
