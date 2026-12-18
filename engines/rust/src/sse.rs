//! Incremental Server-Sent-Events decoding for OpenAI-compatible chat completions.
//!
//! TCP gives no framing guarantees: one network read may contain several `data:` lines,
//! half a line, or trail a comment/heartbeat. The decoder therefore buffers raw bytes and
//! only emits a payload once its terminating `\n` has actually arrived.
//!
//! A trailing line that never got its newline before EOF is deliberately **not** emitted:
//! an unterminated frame is a truncated stream and the caller must classify it as such
//! instead of parsing a half-written JSON payload. (`SseDecoder::buffered_bytes` lets the
//! runner prove that premise.)

use serde_json::Value;

/// Sentinel payload that terminates a well-formed stream.
pub const DONE_SENTINEL: &str = "[DONE]";

/// Field name whose payload carries a token.
const DATA_FIELD: &str = "data";

/// Hard upper bound for one SSE line (or unterminated buffered prefix) to prevent OOM.
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// An SSE line or buffered prefix exceeded [`MAX_LINE_BYTES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineTooLongError;

/// Incremental SSE frame decoder.
#[derive(Debug)]
pub struct SseDecoder {
    /// Raw bytes that have not yet been terminated by `\n`.
    buffer: Vec<u8>,
    max_line_bytes: usize,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self {
            buffer: Vec::new(),
            max_line_bytes: MAX_LINE_BYTES,
        }
    }
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_line_bytes(max_line_bytes: usize) -> Self {
        Self {
            buffer: Vec::new(),
            max_line_bytes: if max_line_bytes > 0 {
                max_line_bytes
            } else {
                MAX_LINE_BYTES
            },
        }
    }

    /// Consume `chunk` and return completed `data:` payloads, failing closed if any line
    /// or buffered prefix exceeds `max_line_bytes`.
    pub fn try_feed(&mut self, chunk: &[u8]) -> Result<Vec<String>, LineTooLongError> {
        let mut payloads = Vec::new();
        if chunk.is_empty() {
            return Ok(payloads);
        }
        if !chunk.contains(&b'\n') && self.buffer.len().saturating_add(chunk.len()) > self.max_line_bytes {
            self.buffer.clear();
            return Err(LineTooLongError);
        }
        self.buffer.extend_from_slice(chunk);

        let mut consumed = 0usize;
        while let Some(offset) = self.buffer[consumed..]
            .iter()
            .position(|&byte| byte == b'\n')
        {
            if offset > self.max_line_bytes {
                self.buffer.clear();
                return Err(LineTooLongError);
            }
            let line_end = consumed + offset;
            if let Some(payload) = parse_sse_line(&self.buffer[consumed..line_end]) {
                payloads.push(payload);
            }
            consumed = line_end + 1;
        }
        if consumed > 0 {
            self.buffer.drain(..consumed);
        }
        if self.buffer.len() > self.max_line_bytes {
            self.buffer.clear();
            return Err(LineTooLongError);
        }
        Ok(payloads)
    }

    /// Convenience wrapper over [`SseDecoder::try_feed`].
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        self.try_feed(chunk).unwrap_or_default()
    }

    /// Bytes held back because their line terminator has not arrived yet.
    pub fn buffered_bytes(&self) -> usize {
        self.buffer.len()
    }
}

/// Parse one `\n`-terminated SSE line, returning the payload of its `data:` field.
fn parse_sse_line(raw_line: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(raw_line);
    let line = text.strip_suffix('\r').unwrap_or(text.as_ref());
    if line.is_empty() || line.starts_with(':') {
        // Blank separator line, or a ": keep-alive" style comment.
        return None;
    }
    let (field_name, value) = line.split_once(':')?;
    if field_name.trim() != DATA_FIELD {
        // event:/id:/retry: and any non-`data` field carry no token.
        return None;
    }
    let payload = value.trim();
    if payload.is_empty() {
        return None;
    }
    Some(payload.to_owned())
}

/// Structural surprise inside an otherwise valid JSON `data:` payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadShapeError;

/// Return the non-empty `choices[0].delta.content` of one chunk, else `None`.
///
/// `Ok(None)` means "this frame carries no token" (finish frame, empty delta, usage-only
/// frame). Anything structurally unexpected is an error so the request is reported as
/// failed instead of being silently counted as a successful token-less request.
pub fn extract_content(event: &Value) -> Result<Option<&str>, PayloadShapeError> {
    let Value::Object(object) = event else {
        return Err(PayloadShapeError);
    };
    let Some(choices) = object.get("choices") else {
        return Ok(None);
    };
    let Value::Array(choices) = choices else {
        // `choices: null` is an absent field for the Python contract.
        if choices.is_null() {
            return Ok(None);
        }
        return Err(PayloadShapeError);
    };
    let Some(first) = choices.first() else {
        return Ok(None);
    };
    let Value::Object(first) = first else {
        return Err(PayloadShapeError);
    };
    let Some(delta) = first.get("delta") else {
        return Ok(None);
    };
    let Value::Object(delta) = delta else {
        // `delta: null` carries no token.
        if delta.is_null() {
            return Ok(None);
        }
        return Err(PayloadShapeError);
    };
    let Some(content) = delta.get("content") else {
        return Ok(None);
    };
    if content.is_null() {
        return Ok(None);
    }
    let Value::String(content) = content else {
        return Err(PayloadShapeError);
    };
    if content.is_empty() {
        return Ok(None);
    }
    Ok(Some(content.as_str()))
}

/// Extract and validate `usage.completion_tokens` from one chunk.
///
/// * `Ok(None)` -- no `usage` field, `usage: null`, or `completion_tokens` absent/null.
/// * `Ok(Some(n))` -- a valid non-negative integer token count.
/// * `Err(PayloadShapeError)` -- `usage` is not a JSON object, or `completion_tokens` is a
///   bool/float/negative/string, so the request must be reported as `invalid_payload`.
pub fn extract_usage_completion_tokens(event: &Value) -> Result<Option<u64>, PayloadShapeError> {
    let Value::Object(object) = event else {
        return Err(PayloadShapeError);
    };
    let Some(usage) = object.get("usage") else {
        return Ok(None);
    };
    if usage.is_null() {
        return Ok(None);
    }
    let Value::Object(usage) = usage else {
        return Err(PayloadShapeError);
    };
    let Some(completion_tokens) = usage.get("completion_tokens") else {
        return Ok(None);
    };
    if completion_tokens.is_null() {
        return Ok(None);
    }
    // `as_u64` is `None` for floats (even `10.0`), negatives and everything non-numeric,
    // so a single check rejects every shape the contract forbids.
    match completion_tokens.as_u64() {
        Some(value) => Ok(Some(value)),
        None => Err(PayloadShapeError),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all(chunks: &[&[u8]]) -> Vec<String> {
        let mut decoder = SseDecoder::new();
        let mut out = Vec::new();
        for chunk in chunks {
            out.extend(decoder.feed(chunk));
        }
        assert_eq!(decoder.buffered_bytes(), 0, "no partial line expected");
        out
    }

    #[test]
    fn sticky_chunk_with_several_frames_is_split() {
        let payloads = decode_all(&[b"data: {\"a\":1}\n\ndata: [DONE]\n\n"]);
        assert_eq!(payloads, vec!["{\"a\":1}".to_owned(), "[DONE]".to_owned()]);
    }

    #[test]
    fn half_line_chunks_reassemble() {
        let payloads = decode_all(&[
            b"data: {\"choi",
            b"ces\":[{\"delta\":{\"con",
            b"tent\":\"tok\"}}]}\n\n",
        ]);
        assert_eq!(payloads.len(), 1);
        assert_eq!(
            payloads[0],
            "{\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}"
        );
    }

    #[test]
    fn byte_at_a_time_never_yields_partial_payloads() {
        let raw: &[u8] = b"data: {\"x\":\"\xe4\xbd\xa0\xe5\xa5\xbd\"}\n\ndata: [DONE]\n\n";
        let mut decoder = SseDecoder::new();
        let mut payloads = Vec::new();
        for byte in raw {
            payloads.extend(decoder.feed(&[*byte]));
        }
        assert_eq!(
            payloads,
            vec![
                "{\"x\":\"\u{4f60}\u{597d}\"}".to_owned(),
                "[DONE]".to_owned()
            ]
        );
    }

    #[test]
    fn crlf_comments_and_foreign_fields_are_ignored() {
        let payloads = decode_all(&[
            b": keep-alive\r\n",
            b"\r\n",
            b"event: ping\r\n",
            b"id: 7\r\n",
            b"retry: 100\r\n",
            b"data:\r\n",
            b"data:   \r\n",
            b"data:{\"ok\":true}\r\n",
            b"\r\n",
        ]);
        assert_eq!(payloads, vec!["{\"ok\":true}".to_owned()]);
    }

    #[test]
    fn unterminated_trailing_line_is_held_back_not_emitted() {
        let mut decoder = SseDecoder::new();
        assert!(decoder.feed(b"data: {\"partial\"").is_empty());
        assert_eq!(decoder.buffered_bytes(), 16);
        // A later chunk completes the line.
        let payloads = decoder.feed(b":true}\n");
        assert_eq!(payloads, vec!["{\"partial\":true}".to_owned()]);
        assert_eq!(decoder.buffered_bytes(), 0);
    }

    #[test]
    fn done_sentinel_is_exact() {
        let payloads = decode_all(&[b"data: [DONE] \ndata: [DONE]x\n"]);
        assert_eq!(payloads[0], DONE_SENTINEL);
        assert_eq!(payloads[1], "[DONE]x");
    }

    #[test]
    fn content_extraction_contract() {
        let token: Value =
            serde_json::from_str(r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#).unwrap();
        assert_eq!(extract_content(&token), Ok(Some("hi")));

        for no_token in [
            r#"{"choices":[{"delta":{}}]}"#,
            r#"{"choices":[{"delta":{"content":""}}]}"#,
            r#"{"choices":[{"delta":{"content":null}}]}"#,
            r#"{"choices":[{"index":0}]}"#,
            r#"{"choices":[]}"#,
            r#"{"choices":null}"#,
            r#"{"choices":[{"delta":null}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"usage":{"completion_tokens":3}}"#,
        ] {
            let value: Value = serde_json::from_str(no_token).unwrap();
            assert_eq!(extract_content(&value), Ok(None), "payload: {no_token}");
        }

        for malformed in [
            r#"[]"#,
            r#""str""#,
            r#"null"#,
            r#"{"choices":"nope"}"#,
            r#"{"choices":["nope"]}"#,
            r#"{"choices":[{"delta":3}]}"#,
            r#"{"choices":[{"delta":{"content":7}}]}"#,
        ] {
            let value: Value = serde_json::from_str(malformed).unwrap();
            assert_eq!(
                extract_content(&value),
                Err(PayloadShapeError),
                "payload: {malformed}"
            );
        }
    }

    #[test]
    fn usage_completion_tokens_contract() {
        let valid = [
            (r#"{"choices":[],"usage":{"completion_tokens":10}}"#, Some(10)),
            (r#"{"usage":{"completion_tokens":0}}"#, Some(0)),
            (r#"{"usage":{"prompt_tokens":5}}"#, None),
            (r#"{"usage":{"completion_tokens":null}}"#, None),
            (r#"{"usage":null}"#, None),
            (r#"{"choices":[]}"#, None),
        ];
        for (payload, expected) in valid {
            let value: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(
                extract_usage_completion_tokens(&value),
                Ok(expected),
                "payload: {payload}"
            );
        }

        for malformed in [
            r#"[]"#,
            r#"{"usage":3}"#,
            r#"{"usage":"nope"}"#,
            r#"{"usage":[]}"#,
            r#"{"usage":{"completion_tokens":"10"}}"#,
            r#"{"usage":{"completion_tokens":true}}"#,
            r#"{"usage":{"completion_tokens":10.0}}"#,
            r#"{"usage":{"completion_tokens":-1}}"#,
        ] {
            let value: Value = serde_json::from_str(malformed).unwrap();
            assert_eq!(
                extract_usage_completion_tokens(&value),
                Err(PayloadShapeError),
                "payload: {malformed}"
            );
        }
    }

    #[test]
    fn usage_only_frame_carries_no_token() {
        let frame: Value = serde_json::from_str(
            r#"{"id":"c3","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":10}}"#,
        )
        .unwrap();
        assert_eq!(extract_content(&frame), Ok(None));
        assert_eq!(extract_usage_completion_tokens(&frame), Ok(Some(10)));
    }

    #[test]
    fn oversized_sse_line_fails_closed_and_clears_buffer() {
        let mut decoder = SseDecoder::with_max_line_bytes(32);
        assert_eq!(
            decoder.try_feed(b"data: {\"ok\":1}\n"),
            Ok(vec!["{\"ok\":1}".to_owned()])
        );
        let too_long = vec![b'a'; 40];
        assert_eq!(decoder.try_feed(&too_long), Err(LineTooLongError));
        assert_eq!(decoder.buffered_bytes(), 0);

        let long_line = format!("data: {}\n", "x".repeat(33));
        assert_eq!(decoder.try_feed(long_line.as_bytes()), Err(LineTooLongError));
        assert_eq!(decoder.buffered_bytes(), 0);
    }
}
