"""Async OpenAI-compatible SSE load runner (T02)."""

from __future__ import annotations

import asyncio
import codecs
import json
import time
from typing import Any

import aiohttp

from infer_bench.metrics import aggregate_report
from infer_bench.scenario import generate_prompts
from infer_bench.schemas import BenchmarkReport, RequestRecord, ScenarioConfig

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"

_SSE_DATA_FIELD = "data"
_DONE_SENTINEL = "[DONE]"


class _MalformedChunkError(ValueError):
    """An SSE frame was valid JSON but not a chat.completion.chunk-shaped object."""


class SSEStreamDecoder:
    """Incremental SSE decoder that is immune to half-line and sticky network chunks.

    TCP gives no framing guarantees, so a chunk may contain several ``data:`` frames, half
    a frame, or split a multi-byte UTF-8 character. Bytes are therefore fed through an
    incremental UTF-8 decoder and lines are only consumed once their ``\\n`` arrived.

    A trailing line that never got its newline before EOF is intentionally *not* emitted:
    an unterminated frame is a truncated stream, and the caller must classify it as such
    instead of parsing a half-written payload.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._buffer = ""

    def feed(self, chunk: bytes) -> list[str]:
        """Consume raw bytes and return the ``data:`` payloads of all completed lines."""
        self._buffer += self._decoder.decode(chunk)
        payloads: list[str] = []
        while True:
            newline = self._buffer.find("\n")
            if newline < 0:
                return payloads
            line = self._buffer[:newline]
            self._buffer = self._buffer[newline + 1 :]
            payload = _parse_sse_line(line)
            if payload is not None:
                payloads.append(payload)


def _parse_sse_line(line: str) -> str | None:
    """Extract the payload of one ``data:`` line; ignore comments, blanks and other fields."""
    if line.endswith("\r"):
        line = line[:-1]
    if not line or line.startswith(":"):
        # Blank separator line, or a ": keep-alive" style comment.
        return None
    field_name, separator, value = line.partition(":")
    if not separator or field_name.strip() != _SSE_DATA_FIELD:
        # event:/id:/retry: and any non-`data` field carry no token.
        return None
    payload = value.strip()
    return payload or None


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


def _request_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _request_payload(scenario: ScenarioConfig, prompt: str) -> dict[str, Any]:
    return {
        "model": scenario.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": scenario.max_tokens,
    }


async def _stream_once(
    session: aiohttp.ClientSession,
    url: str,
    scenario: ScenarioConfig,
    prompt: str,
    api_key: str | None,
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
    timeout = aiohttp.ClientTimeout(total=scenario.timeout_s)

    try:
        async with session.post(
            url,
            json=_request_payload(scenario, prompt),
            headers=_request_headers(api_key),
            timeout=timeout,
        ) as response:
            if not 200 <= response.status < 300:
                return RequestRecord(
                    ok=False,
                    error_type=f"http_{response.status}",
                    status_code=response.status,
                )

            decoder = SSEStreamDecoder()
            first_token_at: float | None = None
            last_token_at: float | None = None
            itl_ms: list[float] = []
            output_tokens = 0
            done_at: float | None = None

            async for chunk in response.content.iter_any():
                if not chunk:
                    continue
                saw_body = True
                for data in decoder.feed(chunk):
                    if data == _DONE_SENTINEL:
                        done_at = time.perf_counter()
                        break
                    try:
                        event = json.loads(data)
                        content = _extract_content(event)
                    except json.JSONDecodeError:
                        return RequestRecord(
                            ok=False,
                            error_type="invalid_json",
                            status_code=response.status,
                        )
                    except _MalformedChunkError:
                        return RequestRecord(
                            ok=False,
                            error_type="invalid_payload",
                            status_code=response.status,
                        )
                    if content is None:
                        continue
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    elif last_token_at is not None:
                        itl_ms.append((now - last_token_at) * 1000.0)
                    last_token_at = now
                    output_tokens += 1
                if done_at is not None:
                    # Nothing after [DONE] is part of the contract; stop reading.
                    break

            if done_at is None:
                return RequestRecord(
                    ok=False,
                    error_type="incomplete_stream",
                    status_code=response.status,
                )
            return RequestRecord(
                ok=True,
                ttft_ms=(first_token_at - started) * 1000.0 if first_token_at else None,
                itl_ms=itl_ms,
                e2e_ms=(done_at - started) * 1000.0,
                output_tokens=output_tokens,
                status_code=response.status,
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
    scenario: ScenarioConfig,
    prompt: str,
    api_key: str | None,
) -> RequestRecord:
    """Run one request under the concurrency limit, always producing a record."""
    async with semaphore:
        try:
            return await _stream_once(session, url, scenario, prompt, api_key)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a bug must surface as a counted failure, never be dropped
            return RequestRecord(ok=False, error_type=f"unexpected_{type(exc).__name__.lower()}")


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

    url = target_url.rstrip("/") + CHAT_COMPLETIONS_PATH
    prompts = generate_prompts(scenario)
    semaphore = asyncio.Semaphore(scenario.max_concurrency)
    arrival_rate = scenario.arrival_rate_rps

    started = time.perf_counter()
    tasks: list[asyncio.Task[RequestRecord]] = []
    async with aiohttp.ClientSession() as session:
        for index, prompt in enumerate(prompts):
            if arrival_rate is not None:
                # Open-loop pacing: request i is dispatched at i / rps seconds after start.
                # Sleeping here (instead of in the worker) keeps the schedule accurate even
                # when the semaphore is saturated.
                delay = (started + index / arrival_rate) - time.perf_counter()
                if delay > 0.0:
                    await asyncio.sleep(delay)
            tasks.append(
                asyncio.create_task(
                    _run_guarded(semaphore, session, url, scenario, prompt, api_key)
                )
            )
        # Every task resolves to a RequestRecord (failures are converted, not raised), so
        # gather cannot lose or reorder a record.
        records = await asyncio.gather(*tasks)

    duration_s = time.perf_counter() - started
    return aggregate_report(scenario.name, target_url, list(records), duration_s)
