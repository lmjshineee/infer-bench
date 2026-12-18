"""Async OpenAI-compatible SSE load runner (T02 + V1A hot-path tuning)."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from typing import Any

import aiohttp

from infer_bench.metrics import aggregate_report
from infer_bench.scenario import generate_prompts, generate_warmup_prompts
from infer_bench.schemas import BenchmarkReport, RequestRecord, ScenarioConfig

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"

_SSE_DATA_FIELD = b"data"
_SSE_DATA_FIELD_SEPARATOR = b":"
_SSE_COMMENT_PREFIX = b":"
_NEWLINE = b"\n"
_CARRIAGE_RETURN = b"\r"
_DONE_SENTINEL = "[DONE]"

# V1A: aiohttp's TCPConnector defaults to limit=100, which silently queues requests once
# max_concurrency exceeds 100. 0 (aiohttp's "unlimited") hands all limiting to the
# asyncio.Semaphore so the scenario is the single source of truth for concurrency.
_CONNECTOR_UNLIMITED = 0

# Let the event loop start in-flight work while a large unpaced batch is dispatched,
# instead of serialising every dispatch before the first connect happens.
_DISPATCH_YIELD_EVERY = 32

# Compact separators: the mock/OpenAI SSE protocol does not need pretty JSON, and the
# request body is (re)built only once per request up front.
_JSON_SEPARATORS = (",", ":")

MAX_SSE_LINE_BYTES = 4 * 1024 * 1024


class SSELineTooLongError(ValueError):
    """An SSE line or unterminated buffer exceeded the maximum allowed length."""


class _MalformedChunkError(ValueError):
    """An SSE frame was valid JSON but not a chat.completion.chunk-shaped object."""


class SSEStreamDecoder:
    """Incremental SSE decoder that is immune to half-line and sticky network chunks.

    TCP gives no framing guarantees, so a chunk may contain several ``data:`` frames, half
    a frame, or split a multi-byte UTF-8 character. Framing is therefore done on *bytes*
    and only complete lines are decoded, which keeps a split UTF-8 sequence inside the
    buffer instead of corrupting it.

    A trailing line that never got its newline before EOF is intentionally *not* emitted:
    an unterminated frame is a truncated stream, and the caller must classify it as such
    instead of parsing a half-written payload.
    """

    __slots__ = ("_buffer", "_max_line_bytes")

    def __init__(self, max_line_bytes: int = MAX_SSE_LINE_BYTES) -> None:
        if max_line_bytes <= 0:
            raise ValueError(f"max_line_bytes must be > 0, got {max_line_bytes}")
        self._buffer = bytearray()
        self._max_line_bytes = max_line_bytes

    def feed(self, chunk: bytes) -> list[str]:
        """Consume raw bytes and return the ``data:`` payloads of all completed lines."""
        buffer = self._buffer
        if not chunk:
            return []
        buffer += chunk
        payloads: list[str] = []
        consumed = 0
        max_bytes = self._max_line_bytes
        while True:
            newline = buffer.find(_NEWLINE, consumed)
            if newline < 0:
                break
            if newline - consumed > max_bytes:
                buffer.clear()
                raise SSELineTooLongError(
                    f"SSE line exceeded maximum length of {max_bytes} bytes"
                )
            payload = _parse_sse_line(buffer[consumed:newline])
            consumed = newline + 1
            if payload is not None:
                payloads.append(payload)
        if consumed:
            del buffer[:consumed]
        if len(buffer) > max_bytes:
            buffer.clear()
            raise SSELineTooLongError(
                f"SSE line exceeded maximum length of {max_bytes} bytes"
            )
        return payloads


def _parse_sse_line(line: bytes) -> str | None:
    """Extract the payload of one ``data:`` line; ignore comments, blanks and other fields."""
    if line.endswith(_CARRIAGE_RETURN):
        line = line[:-1]
    if not line or line.startswith(_SSE_COMMENT_PREFIX):
        # Blank separator line, or a ": keep-alive" style comment.
        return None
    field_name, separator, value = line.partition(_SSE_DATA_FIELD_SEPARATOR)
    if not separator or field_name.strip() != _SSE_DATA_FIELD:
        # event:/id:/retry: and any non-`data` field carry no token.
        return None
    payload = value.strip()
    return payload.decode("utf-8", "replace") if payload else None


def _extract_content(event: Any) -> str | None:
    """Return the non-empty ``choices[0].delta.content`` of one chunk, else ``None``.

    ``None`` means "this frame carries no token" (finish frame, empty delta, usage-only
    frame). Anything structurally unexpected raises ``_MalformedChunkError`` so the request
    is reported as failed instead of being silently counted as a successful token-less one.
    """
    if not isinstance(event, dict):
        raise _MalformedChunkError("chunk payload must be a JSON object")
    choices = event.get("choices")
    if choices is None:
        return None
    if not isinstance(choices, list):
        raise _MalformedChunkError("choices must be a list")
    if not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        raise _MalformedChunkError("choices[0] must be an object")
    delta = first.get("delta")
    if delta is None:
        return None
    if not isinstance(delta, dict):
        raise _MalformedChunkError("choices[0].delta must be an object")
    content = delta.get("content")
    if content is None:
        return None
    if not isinstance(content, str):
        raise _MalformedChunkError("choices[0].delta.content must be a string")
    return content or None


def _extract_usage_completion_tokens(event: Any) -> int | None:
    """Extract and validate ``usage.completion_tokens`` when present on a chunk."""
    if not isinstance(event, dict):
        raise _MalformedChunkError("chunk payload must be a JSON object")
    usage = event.get("usage")
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise _MalformedChunkError("usage must be an object")
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        return None
    if (
        isinstance(completion_tokens, bool)
        or not isinstance(completion_tokens, int)
        or completion_tokens < 0
    ):
        raise _MalformedChunkError("usage.completion_tokens must be a non-negative integer")
    return completion_tokens


def _request_headers(
    api_key: str | None, extra_headers: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build the per-run header set once; the returned dict is reused by every request."""
    headers: dict[str, str] = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    if extra_headers:
        for name, value in extra_headers.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"extra_headers name must be non-empty, got {name!r}")
            if not isinstance(value, str):
                raise ValueError(f"extra_headers[{name!r}] must be a string, got {value!r}")
            if (
                "\r" in name
                or "\n" in name
                or "\x00" in name
                or "\r" in value
                or "\n" in value
                or "\x00" in value
            ):
                raise ValueError("extra_headers must not contain CR, LF, or NUL characters")
            for existing_key in [key for key in headers if key.lower() == name.lower()]:
                del headers[existing_key]
            headers[name] = value
    if api_key:
        if "\r" in api_key or "\n" in api_key or "\x00" in api_key:
            raise ValueError("api_key must not contain CR, LF, or NUL characters")
        for existing_key in [key for key in headers if key.lower() == "authorization"]:
            del headers[existing_key]
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _request_body(scenario: ScenarioConfig, prompt: str) -> bytes:
    """Pre-serialise one request body.

    JSON encoding is pure client overhead; doing it up front keeps it out of the measured
    TTFT window and out of the per-request hot path.
    """
    payload: dict[str, Any] = {
        "model": scenario.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": scenario.max_tokens,
    }
    if scenario.include_usage:
        payload["stream_options"] = {"include_usage": True}
    return json.dumps(payload, separators=_JSON_SEPARATORS).encode("utf-8")


async def _stream_once(
    session: aiohttp.ClientSession,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: aiohttp.ClientTimeout,
) -> RequestRecord:
    """Issue one streaming request and measure TTFT / ITL / E2E for it.

    Timing contract: ``time.perf_counter()`` is read once immediately before the POST is
    handed to aiohttp, so queueing behind ``max_concurrency`` is excluded; TTFT is the
    first chunk with non-empty ``delta.content`` and E2E is the ``data: [DONE]`` frame.

    Failure classification (all ``ok=False``, never counted as latency):
    ``http_<status>`` (non-2xx), ``timeout``, ``incomplete_stream`` (EOF before [DONE]),
    ``invalid_json`` (unparseable frame), ``invalid_payload`` (unexpected chunk shape),
    ``client_error`` (transport failure before any body byte arrived).
    """
    started = time.perf_counter()
    saw_body = False

    try:
        async with session.post(
            url,
            data=body,
            headers=headers,
            timeout=timeout,
        ) as response:
            status = response.status
            if not 200 <= status < 300:
                return RequestRecord(
                    ok=False,
                    error_type=f"http_{status}",
                    status_code=status,
                )

            decoder = SSEStreamDecoder()
            feed = decoder.feed
            content_stream = response.content
            first_token_at: float | None = None
            last_token_at: float | None = None
            itl_ms: list[float] = []
            output_tokens = 0
            usage_completion_tokens: int | None = None
            done_at: float | None = None
            done_seen = False

            # ``readany()`` is what ``iter_any()`` wraps; calling it directly avoids one
            # async-generator frame per SSE frame in the hot path.
            while True:
                chunk = await content_stream.readany()
                if not chunk:
                    # EOF: the stream ended (cleanly or not) before any [DONE] frame.
                    break
                saw_body = True
                try:
                    frames = feed(chunk)
                except SSELineTooLongError:
                    return RequestRecord(
                        ok=False,
                        error_type="invalid_payload",
                        status_code=status,
                    )
                for data in frames:
                    if data == _DONE_SENTINEL:
                        done_at = time.perf_counter()
                        done_seen = True
                        break
                    try:
                        event = json.loads(data)
                        content = _extract_content(event)
                        frame_usage = _extract_usage_completion_tokens(event)
                    except json.JSONDecodeError:
                        return RequestRecord(
                            ok=False,
                            error_type="invalid_json",
                            status_code=status,
                        )
                    except _MalformedChunkError:
                        return RequestRecord(
                            ok=False,
                            error_type="invalid_payload",
                            status_code=status,
                        )
                    if frame_usage is not None:
                        usage_completion_tokens = frame_usage
                    if content is None:
                        continue
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    elif last_token_at is not None:
                        itl_ms.append((now - last_token_at) * 1000.0)
                    last_token_at = now
                    output_tokens += 1
                if done_seen:
                    # Nothing after [DONE] is part of the contract; stop reading.
                    break

            if done_at is None:
                return RequestRecord(
                    ok=False,
                    error_type="incomplete_stream",
                    status_code=status,
                )
            final_tokens = (
                usage_completion_tokens if usage_completion_tokens is not None else output_tokens
            )
            return RequestRecord(
                ok=True,
                ttft_ms=(first_token_at - started) * 1000.0 if first_token_at is not None else None,
                itl_ms=itl_ms,
                e2e_ms=(done_at - started) * 1000.0,
                output_tokens=final_tokens,
                status_code=status,
            )
    except TimeoutError:
        # Covers asyncio.TimeoutError / aiohttp's ServerTimeoutError and ClientTimeout.
        return RequestRecord(ok=False, error_type="timeout")
    except (aiohttp.ClientError, OSError):
        # A transport failure after the first body byte means the stream broke mid-flight;
        # before that it is a plain connection error. Both are recorded, never swallowed.
        error_type = "incomplete_stream" if saw_body else "client_error"
        return RequestRecord(ok=False, error_type=error_type)


async def _run_guarded(
    semaphore: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: aiohttp.ClientTimeout,
) -> RequestRecord:
    """Run one request under the concurrency limit, always producing a record."""
    async with semaphore:
        try:
            return await _stream_once(session, url, body, headers, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a bug must surface as a counted failure, never be dropped
            return RequestRecord(ok=False, error_type=f"unexpected_{type(exc).__name__.lower()}")


async def _cancel_pending(tasks: list[asyncio.Task[Any]]) -> None:
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def run_benchmark(
    scenario: ScenarioConfig,
    target_url: str,
    api_key: str | None = None,
) -> BenchmarkReport:
    """Load-test ``target_url`` according to ``scenario`` and aggregate a report."""
    if scenario.num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {scenario.num_requests}")
    if scenario.max_concurrency <= 0:
        raise ValueError(f"max_concurrency must be > 0, got {scenario.max_concurrency}")

    if not math.isfinite(scenario.timeout_s) or scenario.timeout_s <= 0:
        raise ValueError(f"timeout_s must be a finite number > 0, got {scenario.timeout_s}")

    arrival_rate = scenario.arrival_rate_rps
    if arrival_rate is not None and (not math.isfinite(arrival_rate) or arrival_rate <= 0):
        # Guarded here too (not just in the YAML loader): run_benchmark is public API and
        # a non-positive or non-finite rate would make i / arrival_rate invalid.
        raise ValueError(
            f"arrival_rate_rps must be a finite number > 0 when set, got {arrival_rate}"
        )
    if isinstance(scenario.warmup_requests, bool) or scenario.warmup_requests < 0:
        raise ValueError(f"warmup_requests must be >= 0, got {scenario.warmup_requests}")

    url = target_url.rstrip("/") + CHAT_COMPLETIONS_PATH
    prompts = generate_prompts(scenario)
    headers = _request_headers(api_key, scenario.extra_headers)
    warmup_bodies = [
        _request_body(scenario, prompt) for prompt in generate_warmup_prompts(scenario)
    ]
    bodies = [_request_body(scenario, prompt) for prompt in prompts]
    timeout = aiohttp.ClientTimeout(total=scenario.timeout_s)
    semaphore = asyncio.Semaphore(scenario.max_concurrency)

    connector = aiohttp.TCPConnector(
        limit=_CONNECTOR_UNLIMITED,
        limit_per_host=_CONNECTOR_UNLIMITED,
    )
    async with aiohttp.ClientSession(connector=connector) as session:
        if warmup_bodies:
            warmup_tasks: list[asyncio.Task[RequestRecord]] = []
            try:
                for index, body in enumerate(warmup_bodies):
                    if index % _DISPATCH_YIELD_EVERY == _DISPATCH_YIELD_EVERY - 1:
                        await asyncio.sleep(0)
                    warmup_tasks.append(
                        asyncio.create_task(
                            _run_guarded(semaphore, session, url, body, headers, timeout)
                        )
                    )
                # Warmup responses and latencies are intentionally discarded before `started`.
                await asyncio.gather(*warmup_tasks)
            except BaseException:
                await _cancel_pending(warmup_tasks)
                raise

        started = time.perf_counter()
        tasks: list[asyncio.Task[RequestRecord]] = []
        try:
            for index, body in enumerate(bodies):
                if arrival_rate is not None:
                    # Open-loop pacing: request i is dispatched at i / rps seconds after start.
                    # Sleeping here (instead of in the worker) keeps the schedule accurate even
                    # when the semaphore is saturated.
                    delay = (started + index / arrival_rate) - time.perf_counter()
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                elif index % _DISPATCH_YIELD_EVERY == _DISPATCH_YIELD_EVERY - 1:
                    # Unpaced bursts: yield so already-created requests progress while the
                    # rest of the batch is still being dispatched.
                    await asyncio.sleep(0)
                tasks.append(
                    asyncio.create_task(
                        _run_guarded(semaphore, session, url, body, headers, timeout)
                    )
                )
            # Every task resolves to a RequestRecord (failures are converted, not raised), so
            # gather cannot lose or reorder a record.
            records = await asyncio.gather(*tasks)
        except BaseException:
            await _cancel_pending(tasks)
            raise
        duration_s = time.perf_counter() - started

    return aggregate_report(scenario.name, target_url, list(records), duration_s)
