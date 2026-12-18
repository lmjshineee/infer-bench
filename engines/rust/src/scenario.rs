//! Scenario YAML loading/validation and deterministic prompt generation.
//!
//! The accepted YAML surface is exactly `ScenarioConfig` from
//! `src/infer_bench/schemas.py`. Validation mirrors `infer_bench.scenario`:
//!
//! * the document must be a mapping;
//! * unknown keys are rejected (typos must fail loudly, not be ignored);
//! * `name` / `model` must be non-empty strings, numbers must be numbers (`true` is never
//!   accepted as a count), and documented invariants are enforced.
//!
//! Prompts are deterministic per `seed` and satisfy the shared-prefix contract: the first
//! `ceil(num_requests * shared_prefix_ratio)` prompts start with one identical block of at
//! least [`MIN_SHARED_PREFIX_CHARS`] characters so a prefix-cache mock can hit on it.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde_yaml::{Mapping, Value};

/// The shared block is always at least this long so a mock with `prefix_len = 64` can hit.
pub const MIN_SHARED_PREFIX_CHARS: usize = 64;

/// Alphabet used for deterministic prompt text.
const PROMPT_ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";

const KNOWN_FIELDS: &[&str] = &[
    "name",
    "model",
    "num_requests",
    "max_concurrency",
    "arrival_rate_rps",
    "prompt_chars",
    "shared_prefix_ratio",
    "max_tokens",
    "timeout_s",
    "seed",
    "warmup_requests",
    "include_usage",
    "extra_headers",
];

/// Mirrors `ScenarioConfig` in `src/infer_bench/schemas.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioConfig {
    pub name: String,
    pub model: String,
    pub num_requests: usize,
    pub max_concurrency: usize,
    pub arrival_rate_rps: Option<f64>,
    pub prompt_chars: usize,
    pub shared_prefix_ratio: f64,
    pub max_tokens: u32,
    pub timeout_s: f64,
    pub seed: u64,
    pub warmup_requests: usize,
    pub include_usage: bool,
    pub extra_headers: BTreeMap<String, String>,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            model: "mock-llm".to_owned(),
            num_requests: 10,
            max_concurrency: 4,
            arrival_rate_rps: None,
            prompt_chars: 128,
            shared_prefix_ratio: 0.0,
            max_tokens: 8,
            timeout_s: 10.0,
            seed: 42,
            warmup_requests: 0,
            include_usage: false,
            extra_headers: BTreeMap::new(),
        }
    }
}

/// A scenario could not be read, parsed or validated.
#[derive(Debug)]
pub enum ScenarioError {
    /// The file could not be read.
    Io { path: String, message: String },
    /// The YAML itself is invalid or not a mapping.
    Yaml { path: String, message: String },
    /// The mapping parsed but violates the contract.
    Invalid(String),
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScenarioError::Io { path, message } => {
                write!(f, "cannot read scenario {path}: {message}")
            }
            ScenarioError::Yaml { path, message } => {
                write!(
                    f,
                    "scenario file {path} is not a valid YAML mapping: {message}"
                )
            }
            ScenarioError::Invalid(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ScenarioError {}

/// Read, parse and validate a scenario YAML file.
pub fn load_scenario(path: impl AsRef<Path>) -> Result<ScenarioConfig, ScenarioError> {
    let path = path.as_ref();
    let display = path.display().to_string();
    let text = fs::read_to_string(path).map_err(|error| ScenarioError::Io {
        path: display.clone(),
        message: error.to_string(),
    })?;
    parse_scenario_str(&text).map_err(|error| match error {
        ScenarioError::Invalid(message) => {
            ScenarioError::Invalid(format!("invalid scenario {display}: {message}"))
        }
        ScenarioError::Yaml { message, .. } => ScenarioError::Yaml {
            path: display.clone(),
            message,
        },
        other => other,
    })
}

/// Parse and validate scenario YAML from a string (same rules as [`load_scenario`]).
pub fn parse_scenario_str(text: &str) -> Result<ScenarioConfig, ScenarioError> {
    let value: Value = serde_yaml::from_str(text).map_err(|error| ScenarioError::Yaml {
        path: "<string>".to_owned(),
        message: error.to_string(),
    })?;
    let Value::Mapping(mapping) = value else {
        return Err(ScenarioError::Invalid(
            "scenario file must contain a YAML mapping".to_owned(),
        ));
    };
    scenario_from_mapping(&mapping)
}

fn scenario_from_mapping(mapping: &Mapping) -> Result<ScenarioConfig, ScenarioError> {
    let mut unknown = Vec::new();
    for key in mapping.keys() {
        let name = match key {
            Value::String(name) => name.as_str(),
            other => {
                return Err(ScenarioError::Invalid(format!(
                    "scenario field names must be strings, got {other:?}"
                )))
            }
        };
        if !KNOWN_FIELDS.contains(&name) {
            unknown.push(name.to_owned());
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(ScenarioError::Invalid(format!(
            "scenario file has unknown field(s): {}",
            unknown.join(", ")
        )));
    }

    let defaults = ScenarioConfig::default();
    let name = mapping.get("name").ok_or_else(|| {
        ScenarioError::Invalid("scenario file is missing required field 'name'".to_owned())
    })?;

    let scenario = ScenarioConfig {
        name: as_str("name", name)?,
        model: optional_str(mapping, "model")?.unwrap_or(defaults.model),
        num_requests: optional_positive_usize(mapping, "num_requests")?
            .unwrap_or(defaults.num_requests),
        max_concurrency: optional_positive_usize(mapping, "max_concurrency")?
            .unwrap_or(defaults.max_concurrency),
        arrival_rate_rps: optional_float(mapping, "arrival_rate_rps")?,
        prompt_chars: optional_positive_usize(mapping, "prompt_chars")?
            .unwrap_or(defaults.prompt_chars),
        shared_prefix_ratio: optional_float(mapping, "shared_prefix_ratio")?
            .unwrap_or(defaults.shared_prefix_ratio),
        max_tokens: optional_positive_usize(mapping, "max_tokens")?.map_or(
            Ok(defaults.max_tokens),
            |value| {
                u32::try_from(value).map_err(|_| {
                    ScenarioError::Invalid(format!(
                        "scenario field 'max_tokens' is out of range, got {value}"
                    ))
                })
            },
        )?,
        timeout_s: optional_float(mapping, "timeout_s")?.unwrap_or(defaults.timeout_s),
        seed: optional_int(mapping, "seed")?.unwrap_or(defaults.seed as i64) as u64,
        warmup_requests: optional_non_negative_usize(mapping, "warmup_requests")?
            .unwrap_or(defaults.warmup_requests),
        include_usage: optional_bool(mapping, "include_usage")?.unwrap_or(defaults.include_usage),
        extra_headers: optional_headers(mapping, "extra_headers")?,
    };
    validate(&scenario)?;
    Ok(scenario)
}

/// Maximum finite `timeout_s` accepted (1 year), avoiding `Duration::from_secs_f64` overflow.
pub const MAX_TIMEOUT_SECS: f64 = 86_400.0 * 365.0;

fn validate(scenario: &ScenarioConfig) -> Result<(), ScenarioError> {
    if scenario.num_requests == 0 {
        return Err(ScenarioError::Invalid(format!(
            "num_requests must be > 0, got {}",
            scenario.num_requests
        )));
    }
    if scenario.max_concurrency == 0 {
        return Err(ScenarioError::Invalid(format!(
            "max_concurrency must be > 0, got {}",
            scenario.max_concurrency
        )));
    }
    if !(0.0..=1.0).contains(&scenario.shared_prefix_ratio) {
        return Err(ScenarioError::Invalid(format!(
            "shared_prefix_ratio must be within [0.0, 1.0], got {}",
            scenario.shared_prefix_ratio
        )));
    }
    if scenario.prompt_chars == 0 {
        return Err(ScenarioError::Invalid(
            "prompt_chars must be > 0, got 0".to_owned(),
        ));
    }
    if scenario.max_tokens == 0 {
        return Err(ScenarioError::Invalid(
            "max_tokens must be > 0, got 0".to_owned(),
        ));
    }
    if !scenario.timeout_s.is_finite()
        || scenario.timeout_s <= 0.0
        || scenario.timeout_s > MAX_TIMEOUT_SECS
    {
        return Err(ScenarioError::Invalid(format!(
            "timeout_s must be a finite number in (0, {MAX_TIMEOUT_SECS}], got {}",
            scenario.timeout_s
        )));
    }
    if let Some(rate) = scenario.arrival_rate_rps {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(ScenarioError::Invalid(format!(
                "arrival_rate_rps must be > 0 when set, got {rate}"
            )));
        }
    }
    // `warmup_requests` is a `usize` (non-negative by construction) and `include_usage` is a
    // `bool`; only `extra_headers` still needs re-checking because `ScenarioConfig` is a
    // public struct that callers may build without going through the YAML loader.
    validate_extra_headers(&scenario.extra_headers)?;
    Ok(())
}

/// Validate `extra_headers` independently of the YAML loader (also used by the runner).
///
/// Header names must be non-empty and non-whitespace; neither name nor value may contain
/// CR or LF (header injection).
pub fn validate_extra_headers(headers: &BTreeMap<String, String>) -> Result<(), ScenarioError> {
    for (name, value) in headers {
        if name.trim().is_empty() {
            return Err(ScenarioError::Invalid(
                "extra_headers header name must be a non-empty string".to_owned(),
            ));
        }
        if name.contains('\r')
            || name.contains('\n')
            || name.contains('\0')
            || value.contains('\r')
            || value.contains('\n')
            || value.contains('\0')
        {
            return Err(ScenarioError::Invalid(
                "extra_headers must not contain CR, LF, or NUL characters".to_owned(),
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ YAML type helpers

fn as_str(key: &str, value: &Value) -> Result<String, ScenarioError> {
    match value {
        Value::String(text) if !text.trim().is_empty() => Ok(text.clone()),
        other => Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a non-empty string, got {other:?}"
        ))),
    }
}

fn optional_str(mapping: &Mapping, key: &str) -> Result<Option<String>, ScenarioError> {
    mapping.get(key).map(|value| as_str(key, value)).transpose()
}

fn optional_int(mapping: &Mapping, key: &str) -> Result<Option<i64>, ScenarioError> {
    let Some(value) = mapping.get(key) else {
        return Ok(None);
    };
    let Value::Number(number) = value else {
        return Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be an integer, got {value:?}"
        )));
    };
    number.as_i64().map(Some).ok_or_else(|| {
        ScenarioError::Invalid(format!(
            "scenario field '{key}' must be an integer, got {number:?}"
        ))
    })
}

/// Parse a strictly positive integer field (a negative value must never be silently
/// reinterpreted as a huge `usize`).
fn optional_positive_usize(mapping: &Mapping, key: &str) -> Result<Option<usize>, ScenarioError> {
    match optional_int(mapping, key)? {
        None => Ok(None),
        Some(value) if value > 0 => Ok(Some(value as usize)),
        Some(value) => Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be > 0, got {value}"
        ))),
    }
}

/// Parse an integer field that must be `>= 0` (rejects bool, float and negative values).
fn optional_non_negative_usize(
    mapping: &Mapping,
    key: &str,
) -> Result<Option<usize>, ScenarioError> {
    match mapping.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => match number.as_i64() {
            Some(value) if value >= 0 => usize::try_from(value).map(Some).map_err(|_| {
                ScenarioError::Invalid(format!(
                    "scenario field '{key}' is out of range, got {value}"
                ))
            }),
            Some(value) => Err(ScenarioError::Invalid(format!(
                "scenario field '{key}' must be >= 0, got {value}"
            ))),
            None => Err(ScenarioError::Invalid(format!(
                "scenario field '{key}' must be an integer, got {number:?}"
            ))),
        },
        Some(other) => Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be an integer, got {other:?}"
        ))),
    }
}

/// Parse a strictly boolean field (YAML `true` / `false` only; strings and ints fail).
fn optional_bool(mapping: &Mapping, key: &str) -> Result<Option<bool>, ScenarioError> {
    match mapping.get(key) {
        None => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a boolean, got {other:?}"
        ))),
    }
}

/// Parse the flat `string -> string` `extra_headers` mapping (`null` means empty).
fn optional_headers(
    mapping: &Mapping,
    key: &str,
) -> Result<BTreeMap<String, String>, ScenarioError> {
    let Some(value) = mapping.get(key) else {
        return Ok(BTreeMap::new());
    };
    if value.is_null() {
        return Ok(BTreeMap::new());
    }
    let Value::Mapping(raw) = value else {
        return Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a mapping, got {value:?}"
        )));
    };
    let mut headers = BTreeMap::new();
    for (raw_name, raw_value) in raw {
        let Value::String(name) = raw_name else {
            return Err(ScenarioError::Invalid(format!(
                "scenario field '{key}' header name must be a non-empty string, got {raw_name:?}"
            )));
        };
        if name.trim().is_empty() {
            return Err(ScenarioError::Invalid(format!(
                "scenario field '{key}' header name must be a non-empty string, got {name:?}"
            )));
        }
        let Value::String(header_value) = raw_value else {
            return Err(ScenarioError::Invalid(format!(
                "scenario field '{key}[{name:?}]' must be a string, got {raw_value:?}"
            )));
        };
        if name.contains('\r')
            || name.contains('\n')
            || header_value.contains('\r')
            || header_value.contains('\n')
        {
            return Err(ScenarioError::Invalid(format!(
                "scenario field '{key}' must not contain CR or LF characters"
            )));
        }
        headers.insert(name.clone(), header_value.clone());
    }
    Ok(headers)
}

fn optional_float(mapping: &Mapping, key: &str) -> Result<Option<f64>, ScenarioError> {
    let Some(value) = mapping.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        // `arrival_rate_rps: null` is the documented "no pacing" spelling; every other
        // field treats an explicit null as a type error, exactly like the Python loader.
        if key == "arrival_rate_rps" {
            return Ok(None);
        }
        return Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a number, got null"
        )));
    }
    let Value::Number(number) = value else {
        return Err(ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a number, got {value:?}"
        )));
    };
    number.as_f64().map(Some).ok_or_else(|| {
        ScenarioError::Invalid(format!(
            "scenario field '{key}' must be a number, got {number:?}"
        ))
    })
}

// ------------------------------------------------------------------ prompts

/// Deterministic SplitMix64 PRNG: no external dependency, stable across platforms and
/// release builds, and fast enough that prompt generation never distorts a benchmark.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform index in `0..bound` via rejection sampling (matches Python and C++).
    fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let bound64 = bound as u64;
        let limit = u64::MAX - (u64::MAX % bound64);
        loop {
            let value = self.next_u64();
            if value < limit {
                return (value % bound64) as usize;
            }
        }
    }
}

fn push_random_text(rng: &mut SplitMix64, length: usize, out: &mut String) {
    out.reserve(length);
    for _ in 0..length {
        let index = rng.below(PROMPT_ALPHABET.len());
        out.push(PROMPT_ALPHABET[index] as char);
    }
}

/// Build `num_requests` prompts deterministically from `seed`.
///
/// Layout per prompt: `<prefix><random tail>`.
///
/// * The first `ceil(num_requests * shared_prefix_ratio)` prompts share one identical
///   random prefix of at least 64 characters (the ratio is covered exactly or slightly
///   over-sampled, never under-sampled).
/// * Remaining prompts start with an index-tagged, collision-free prefix so their first 64
///   characters never match each other or the shared block.
/// * Total length is `max(prompt_chars, 64)`; the shared-prefix contract wins over a
///   shorter length target.
pub fn generate_prompts(scenario: &ScenarioConfig) -> Vec<String> {
    let mut rng = SplitMix64(scenario.seed);
    let total_chars = scenario.prompt_chars.max(MIN_SHARED_PREFIX_CHARS);
    let prefix_len = (total_chars / 2).max(MIN_SHARED_PREFIX_CHARS);
    let tail_len = total_chars - prefix_len;
    let requested_shared = (scenario.num_requests as f64 * scenario.shared_prefix_ratio).ceil();
    let shared_count = if requested_shared.is_finite() && requested_shared > 0.0 {
        (requested_shared as usize).min(scenario.num_requests)
    } else {
        0
    };

    let mut shared_prefix = String::with_capacity(prefix_len);
    push_random_text(&mut rng, prefix_len, &mut shared_prefix);

    let mut prompts = Vec::with_capacity(scenario.num_requests);
    for index in 0..scenario.num_requests {
        let mut prompt = String::with_capacity(total_chars);
        if index < shared_count {
            prompt.push_str(&shared_prefix);
        } else {
            let tag = format!("u{index:06}-");
            prompt.push_str(&tag);
            push_random_text(&mut rng, prefix_len.saturating_sub(tag.len()), &mut prompt);
        }
        push_random_text(&mut rng, tail_len, &mut prompt);
        debug_assert_eq!(prompt.len(), total_chars);
        prompts.push(prompt);
    }
    prompts
}

/// Build `warmup_requests` deterministic warm-up prompts from an independent seed.
///
/// The seed is derived as `seed ^ 0x5A5A5A5A` and every prompt starts with a
/// `"warmup-000000-"`-style tag, so warm-up traffic can never be confused with (or
/// mutate the PRNG stream of) the measured prompts produced by [`generate_prompts`].
pub fn generate_warmup_prompts(scenario: &ScenarioConfig) -> Vec<String> {
    if scenario.warmup_requests == 0 {
        return Vec::new();
    }
    let mut rng = SplitMix64(scenario.seed ^ 0x5A5A_5A5A);
    let total_chars = scenario.prompt_chars.max(MIN_SHARED_PREFIX_CHARS);
    let mut prompts = Vec::with_capacity(scenario.warmup_requests);
    for index in 0..scenario.warmup_requests {
        let tag = format!("warmup-{index:06}-");
        let mut prompt = String::with_capacity(total_chars);
        prompt.push_str(&tag);
        push_random_text(&mut rng, total_chars.saturating_sub(tag.len()), &mut prompt);
        debug_assert_eq!(prompt.len(), total_chars);
        prompts.push(prompt);
    }
    prompts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(yaml: &str) -> Result<ScenarioConfig, ScenarioError> {
        parse_scenario_str(yaml)
    }

    #[test]
    fn defaults_match_the_python_dataclass() {
        let scenario = parse("name: demo\n").unwrap();
        assert_eq!(scenario.name, "demo");
        assert_eq!(scenario.model, "mock-llm");
        assert_eq!(scenario.num_requests, 10);
        assert_eq!(scenario.max_concurrency, 4);
        assert_eq!(scenario.arrival_rate_rps, None);
        assert_eq!(scenario.prompt_chars, 128);
        assert_eq!(scenario.shared_prefix_ratio, 0.0);
        assert_eq!(scenario.max_tokens, 8);
        assert_eq!(scenario.timeout_s, 10.0);
        assert_eq!(scenario.seed, 42);
        assert_eq!(scenario.warmup_requests, 0);
        assert!(!scenario.include_usage);
        assert!(scenario.extra_headers.is_empty());
    }

    #[test]
    fn v3_fields_parse_and_default_to_the_python_values() {
        let scenario = parse(
            "name: v3\nwarmup_requests: 3\ninclude_usage: true\nextra_headers:\n  X-Tenant-Id: bench-v3\n  X-Trace-Tag: real-target\n",
        )
        .unwrap();
        assert_eq!(scenario.warmup_requests, 3);
        assert!(scenario.include_usage);
        assert_eq!(
            scenario.extra_headers,
            BTreeMap::from([
                ("X-Tenant-Id".to_owned(), "bench-v3".to_owned()),
                ("X-Trace-Tag".to_owned(), "real-target".to_owned()),
            ])
        );
        // `warmup_requests: 0` is explicitly allowed and `extra_headers: null` is empty.
        let zero = parse("name: v3\nwarmup_requests: 0\nextra_headers: null\n").unwrap();
        assert_eq!(zero.warmup_requests, 0);
        assert!(zero.extra_headers.is_empty());
        let empty = parse("name: v3\nextra_headers: {}\n").unwrap();
        assert!(empty.extra_headers.is_empty());
    }

    #[test]
    fn v3_field_types_are_strict() {
        for bad in [
            "name: x\nwarmup_requests: -1\n",
            "name: x\nwarmup_requests: true\n",
            "name: x\nwarmup_requests: 1.5\n",
            "name: x\nwarmup_requests: \"2\"\n",
            "name: x\nwarmup_requests: null\n",
        ] {
            assert!(parse(bad).is_err(), "should be rejected: {bad:?}");
        }
        for bad in [
            "name: x\ninclude_usage: \"yes\"\n",
            "name: x\ninclude_usage: 1\n",
            "name: x\ninclude_usage: 0\n",
            "name: x\ninclude_usage: null\n",
        ] {
            assert!(parse(bad).is_err(), "should be rejected: {bad:?}");
        }
        assert!(!parse("name: x\ninclude_usage: false\n").unwrap().include_usage);
    }

    #[test]
    fn extra_headers_validation_matches_the_python_contract() {
        for bad in [
            "name: x\nextra_headers: [a, b]\n",
            "name: x\nextra_headers: nope\n",
            "name: x\nextra_headers:\n  \"\": v\n",
            "name: x\nextra_headers:\n  \"   \": v\n",
            "name: x\nextra_headers:\n  X-Num: 7\n",
            "name: x\nextra_headers:\n  X-Bool: true\n",
            "name: x\nextra_headers:\n  X-Null: null\n",
            "name: x\nextra_headers:\n  \"X-Bad\\r\\nInjected\": v\n",
            "name: x\nextra_headers:\n  X-Bad: \"v\\nnext\"\n",
        ] {
            assert!(parse(bad).is_err(), "should be rejected: {bad:?}");
        }
        // Empty header values are strings and therefore legal.
        let empty_value = parse("name: x\nextra_headers:\n  X-Empty: \"\"\n").unwrap();
        assert_eq!(empty_value.extra_headers.get("X-Empty"), Some(&String::new()));
    }

    #[test]
    fn warmup_prompts_do_not_disturb_measured_prompts() {
        let mut scenario = parse(
            "name: x\nnum_requests: 6\nwarmup_requests: 4\nprompt_chars: 96\nseed: 7\n",
        )
        .unwrap();
        let measured_before = generate_prompts(&scenario);
        let warmup = generate_warmup_prompts(&scenario);
        assert_eq!(warmup.len(), 4);
        assert_eq!(warmup, generate_warmup_prompts(&scenario));
        for (index, prompt) in warmup.iter().enumerate() {
            assert_eq!(prompt.len(), 96);
            assert!(prompt.starts_with(&format!("warmup-{index:06}-")));
        }
        assert_eq!(generate_prompts(&scenario), measured_before);
        scenario.warmup_requests = 0;
        assert!(generate_warmup_prompts(&scenario).is_empty());
    }

    #[test]
    fn real_high_conc_scenario_parses() {
        let text = include_str!("../../../scenarios/v1_high_conc.yaml");
        let scenario = parse(text).unwrap();
        assert_eq!(scenario.name, "v1-high-conc");
        assert_eq!(scenario.num_requests, 600);
        assert_eq!(scenario.max_concurrency, 200);
        assert_eq!(scenario.shared_prefix_ratio, 0.5);
        assert_eq!(scenario.max_tokens, 8);
        assert_eq!(scenario.timeout_s, 15.0);
        assert_eq!(scenario.seed, 42);
    }

    #[test]
    fn unknown_field_is_rejected() {
        let error = parse("name: x\nnmu_requests: 3\n").unwrap_err();
        assert!(error.to_string().contains("unknown field"), "{error}");
        assert!(error.to_string().contains("nmu_requests"), "{error}");
    }

    #[test]
    fn missing_name_is_rejected() {
        let error = parse("num_requests: 3\n").unwrap_err();
        assert!(error.to_string().contains("'name'"), "{error}");
    }

    #[test]
    fn non_mapping_document_is_rejected() {
        assert!(parse("- a\n- b\n").is_err());
        assert!(parse("just a scalar").is_err());
    }

    #[test]
    fn booleans_are_not_numbers() {
        assert!(parse("name: x\nnum_requests: true\n").is_err());
        assert!(parse("name: x\ntimeout_s: false\n").is_err());
    }

    #[test]
    fn wrong_types_are_rejected() {
        assert!(parse("name: x\nnum_requests: \"3\"\n").is_err());
        assert!(parse("name: x\nnum_requests: 3.5\n").is_err());
        assert!(parse("name: \"\"\n").is_err());
        assert!(parse("name: x\nmodel: 7\n").is_err());
    }

    #[test]
    fn invariants_are_enforced() {
        assert!(parse("name: x\nnum_requests: 0\n").is_err());
        assert!(parse("name: x\nmax_concurrency: 0\n").is_err());
        assert!(parse("name: x\nshared_prefix_ratio: 1.5\n").is_err());
        assert!(parse("name: x\nshared_prefix_ratio: -0.1\n").is_err());
        assert!(parse("name: x\nprompt_chars: 0\n").is_err());
        assert!(parse("name: x\nmax_tokens: 0\n").is_err());
        assert!(parse("name: x\ntimeout_s: 0\n").is_err());
        assert!(parse("name: x\narrival_rate_rps: 0\n").is_err());
        assert!(parse("name: x\narrival_rate_rps: -5\n").is_err());
        assert!(parse("name: x\narrival_rate_rps: 12.5\n").is_ok());
        assert!(parse("name: x\narrival_rate_rps: null\n").is_ok());
    }

    #[test]
    fn prompts_are_deterministic_and_length_bounded() {
        let scenario = parse(
            "name: x\nnum_requests: 12\nprompt_chars: 128\nshared_prefix_ratio: 0.5\nseed: 7\n",
        )
        .unwrap();
        let first = generate_prompts(&scenario);
        let second = generate_prompts(&scenario);
        assert_eq!(first, second);
        assert_eq!(first.len(), 12);
        for prompt in &first {
            assert_eq!(prompt.len(), 128);
        }
    }

    #[test]
    fn shared_prefix_ratio_creates_one_common_block() {
        let scenario =
            parse("name: x\nnum_requests: 10\nprompt_chars: 128\nshared_prefix_ratio: 0.5\n")
                .unwrap();
        let prompts = generate_prompts(&scenario);
        let shared = &prompts[0][..MIN_SHARED_PREFIX_CHARS];
        for prompt in prompts.iter().take(5) {
            assert_eq!(&prompt[..MIN_SHARED_PREFIX_CHARS], shared);
        }
        // Unique prompts must not collide with the shared block or with each other.
        for (index, prompt) in prompts.iter().enumerate().skip(5) {
            assert_ne!(&prompt[..MIN_SHARED_PREFIX_CHARS], shared, "index {index}");
        }
        let unique: std::collections::HashSet<&str> = prompts
            .iter()
            .skip(5)
            .map(|p| &p[..MIN_SHARED_PREFIX_CHARS])
            .collect();
        assert_eq!(unique.len(), 5);
    }

    #[test]
    fn short_prompt_chars_still_gets_a_64_char_shared_block() {
        let scenario =
            parse("name: x\nnum_requests: 4\nprompt_chars: 10\nshared_prefix_ratio: 1.0\n")
                .unwrap();
        let prompts = generate_prompts(&scenario);
        assert_eq!(prompts.len(), 4);
        for prompt in &prompts {
            assert_eq!(prompt.len(), MIN_SHARED_PREFIX_CHARS);
            assert_eq!(prompt, &prompts[0]);
        }
    }

    #[test]
    fn zero_ratio_means_no_shared_block() {
        let scenario = parse("name: x\nnum_requests: 8\nshared_prefix_ratio: 0.0\n").unwrap();
        let prompts = generate_prompts(&scenario);
        let unique: std::collections::HashSet<&str> = prompts
            .iter()
            .map(|p| &p[..MIN_SHARED_PREFIX_CHARS])
            .collect();
        assert_eq!(unique.len(), prompts.len());
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let error = load_scenario("/nonexistent/scenario.yaml").unwrap_err();
        assert!(matches!(error, ScenarioError::Io { .. }), "{error}");
    }
}
