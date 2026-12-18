"""Deterministic OpenAI-compatible Mock SSE Server (T01)."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
import uuid
from types import TracebackType
from typing import Any

import aiohttp
from aiohttp import web

from infer_bench.schemas import MockConfig

# Guard rail: an absurd max_tokens would keep a mock connection busy for hours.
_MAX_OUTPUT_TOKENS = 4096
_MAX_PREFIX_CACHE_ENTRIES = 100_000

_SSE_CONTENT_TYPE = "text/event-stream"
_SSE_CACHE_CONTROL = "no-cache"

# Fixed seed keeps the fail_rate injection reproducible run-to-run.
_RNG_SEED = 0xC0FFEE


def _aiohttp_version() -> tuple[int, int]:
    parts = aiohttp.__version__.split(".")[:2]
    return int(parts[0]), int(parts[1])


# aiohttp >= 3.14 flushes inside write() and deprecates drain(); older releases need
# an explicit drain() to guarantee one TCP write per SSE frame.
_DRAIN_AFTER_WRITE = _aiohttp_version() < (3, 14)


def _sse_data(data: str) -> bytes:
    """Encode one SSE `data:` frame (terminated by a blank line)."""
    return f"data: {data}\n\n".encode()


def _sse_json(payload: dict[str, Any]) -> bytes:
    return _sse_data(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _token_texts(count: int) -> list[str]:
    """Deterministic non-empty token contents so every chunk counts as one token."""
    return [f" token{i}" for i in range(count)]


def _extract_prompt(payload: dict[str, Any]) -> str:
    """Flatten `messages[].content` (string or multimodal list) into plain prompt text."""
    parts: list[str] = []
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
    if not parts:
        legacy_prompt = payload.get("prompt")
        if isinstance(legacy_prompt, str):
            parts.append(legacy_prompt)
    return "".join(parts)


def _error_response(status: int, message: str, code: str) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": "mock_error", "code": code}},
        status=status,
    )


def _validate_mock_config(config: MockConfig) -> None:
    if (
        isinstance(config.port, bool)
        or not isinstance(config.port, int)
        or not 0 <= config.port <= 65535
    ):
        raise ValueError(f"MockConfig.port must be an integer in [0, 65535], got {config.port!r}")
    for field_name in ("ttft_ms", "itl_ms", "prefix_cache_ttft_factor"):
        raw = getattr(config, field_name)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
            or float(raw) < 0.0
        ):
            raise ValueError(f"MockConfig.{field_name} must be a finite number >= 0, got {raw!r}")
    if (
        isinstance(config.default_output_tokens, bool)
        or not isinstance(config.default_output_tokens, int)
        or not 1 <= config.default_output_tokens <= _MAX_OUTPUT_TOKENS
    ):
        raise ValueError(
            f"MockConfig.default_output_tokens must be an integer in [1, {_MAX_OUTPUT_TOKENS}], "
            f"got {config.default_output_tokens!r}"
        )
    if isinstance(config.prefix_len, bool) or not isinstance(config.prefix_len, int):
        raise ValueError(f"MockConfig.prefix_len must be an integer, got {config.prefix_len!r}")
    if (
        isinstance(config.fail_rate, bool)
        or not isinstance(config.fail_rate, (int, float))
        or not math.isfinite(float(config.fail_rate))
        or not 0.0 <= float(config.fail_rate) <= 1.0
    ):
        raise ValueError(
            f"MockConfig.fail_rate must be a finite number in [0, 1], got {config.fail_rate!r}"
        )
    if config.disconnect_after_tokens is not None and (
        isinstance(config.disconnect_after_tokens, bool)
        or not isinstance(config.disconnect_after_tokens, int)
        or config.disconnect_after_tokens < 0
    ):
        raise ValueError(
            "MockConfig.disconnect_after_tokens must be an integer >= 0 or None, "
            f"got {config.disconnect_after_tokens!r}"
        )


class MockSSEServer:
    """Async local mock server implementing POST /v1/chat/completions with SSE streaming."""

    def __init__(self, config: MockConfig) -> None:
        _validate_mock_config(config)
        self.config = config
        self._app = web.Application()
        self._app.router.add_get("/v1/models", self._handle_models)
        self._app.router.add_get("/health", self._handle_health)
        self._app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._rng = random.Random(_RNG_SEED)
        self._seen_prefixes: set[str] = set()
        self._stats: dict[str, int] = {
            "requests_total": 0,
            "stream_requests": 0,
            "non_stream_requests": 0,
            "completed_requests": 0,
            "bad_requests": 0,
            "prefix_cache_hits": 0,
            "injected_failures": 0,
            "injected_disconnects": 0,
            "client_disconnects": 0,
        }

    # ------------------------------------------------------------------ lifecycle

    @property
    def base_url(self) -> str:
        if self._bound_port is None:
            raise RuntimeError("MockSSEServer is not running; call start() first")
        host = self.config.host
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self._bound_port}"

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    async def start(self) -> None:
        if self._runner is not None:
            raise RuntimeError("MockSSEServer is already running")
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        # port == 0 means "let the OS pick a free port"; otherwise bind the requested one.
        site = web.TCPSite(runner, self.config.host, self.config.port)
        try:
            await site.start()
        except BaseException:
            await runner.cleanup()
            raise
        self._runner = runner
        self._site = site
        self._bound_port = self._resolve_bound_port(runner, site)

    def _resolve_bound_port(self, runner: web.AppRunner, site: web.TCPSite) -> int:
        for address in runner.addresses:
            return int(address[1])
        server = getattr(site, "_server", None)
        sockets = getattr(server, "sockets", None) or []
        if sockets:
            return int(sockets[0].getsockname()[1])
        raise RuntimeError("unable to determine bound port of MockSSEServer")

    async def stop(self) -> None:
        runner, self._runner = self._runner, None
        self._site = None
        self._bound_port = None
        if runner is not None:
            await runner.cleanup()

    async def __aenter__(self) -> MockSSEServer:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    # ------------------------------------------------------------------ handlers

    async def _handle_models(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {"object": "list", "data": [{"id": "mock-llm", "object": "model"}]}
        )

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def _handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        self._stats["requests_total"] += 1

        try:
            body = await request.text()
        except UnicodeDecodeError:
            self._stats["bad_requests"] += 1
            return _error_response(400, "request body is not valid UTF-8", "invalid_json")
        try:
            # Parse manually so a missing/wrong Content-Type is not rejected by aiohttp
            # before we can answer with the documented 400 error payload.
            payload = json.loads(body) if body.strip() else None
        except json.JSONDecodeError:
            self._stats["bad_requests"] += 1
            return _error_response(400, "request body is not valid JSON", "invalid_json")
        if not isinstance(payload, dict):
            self._stats["bad_requests"] += 1
            return _error_response(400, "request body must be a JSON object", "invalid_json")

        if self.config.fail_rate > 0.0 and self._rng.random() < self.config.fail_rate:
            self._stats["injected_failures"] += 1
            return _error_response(503, "injected failure", "mock_injected_failure")

        output_tokens, tokens_error = self._resolve_output_tokens(payload)
        if tokens_error is not None:
            self._stats["bad_requests"] += 1
            return _error_response(400, tokens_error, "invalid_max_tokens")

        prompt = _extract_prompt(payload)
        effective_ttft_ms = self._resolve_effective_ttft(prompt)
        model = payload.get("model")
        if not isinstance(model, str) or not model:
            model = "mock-llm"

        if not payload.get("stream", False):
            return await self._respond_non_stream(model, output_tokens, effective_ttft_ms)

        self._stats["stream_requests"] += 1
        return await self._respond_stream(request, model, output_tokens, effective_ttft_ms)

    def _resolve_output_tokens(self, payload: dict[str, Any]) -> tuple[int, str | None]:
        raw = payload.get("max_tokens")
        if raw is None:
            raw = payload.get("max_completion_tokens")
        if raw is None:
            return self.config.default_output_tokens, None
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return 0, "max_tokens must be a positive integer"
        if isinstance(raw, float):
            if not raw.is_integer():
                return 0, "max_tokens must be a positive integer"
            raw = int(raw)
        if raw <= 0:
            return 0, "max_tokens must be a positive integer"
        if raw > _MAX_OUTPUT_TOKENS:
            return 0, f"max_tokens must be <= {_MAX_OUTPUT_TOKENS}"
        return raw, None

    def _resolve_effective_ttft(self, prompt: str) -> float:
        """Simulate prefix-cache lookup: a repeated prompt prefix shortens TTFT.

        Cache key decision (T01): the key is ``prompt[:prefix_len]``. A prompt shorter
        than ``prefix_len`` uses its whole text as the key, because in a real engine the
        entire (block-aligned) prompt is exactly what gets cached -- so two identical
        short prompts legitimately hit, while distinct short prompts never collide.
        ``prefix_len <= 0`` disables the cache entirely; an empty prompt is never cached.
        """
        if self.config.prefix_len <= 0 or not prompt:
            return self.config.ttft_ms
        prefix_key = prompt[: self.config.prefix_len]
        if prefix_key in self._seen_prefixes:
            self._stats["prefix_cache_hits"] += 1
            return self.config.ttft_ms * self.config.prefix_cache_ttft_factor
        if len(self._seen_prefixes) < _MAX_PREFIX_CACHE_ENTRIES:
            self._seen_prefixes.add(prefix_key)
        return self.config.ttft_ms

    # ------------------------------------------------------------------ responses

    async def _send_frame(self, response: web.StreamResponse, frame: bytes) -> None:
        """Write exactly one SSE frame and flush it so client TTFT/ITL is not distorted.

        Flush contract (T01): every frame must reach the socket on its own, otherwise a
        buffered mock server would measure ~0 ms TTFT and bogus ITL.

        * aiohttp >= 3.14: ``write()`` commits the frame to the transport immediately
          (``http_writer.StreamWriter.write`` -> ``transport.write``) and only awaits
          backpressure above 64 KiB, so no extra call is needed. ``drain()`` is
          deprecated there (emits ``DeprecationWarning`` on every frame).
        * aiohttp < 3.14: ``drain()`` is the documented flush primitive, so call it.
        """
        await response.write(frame)
        if _DRAIN_AFTER_WRITE:
            await response.drain()

    async def _respond_non_stream(
        self, model: str, output_tokens: int, effective_ttft_ms: float
    ) -> web.Response:
        self._stats["non_stream_requests"] += 1
        total_s = (effective_ttft_ms + self.config.itl_ms * max(output_tokens - 1, 0)) / 1000.0
        await asyncio.sleep(total_s)
        text = "".join(_token_texts(output_tokens))
        self._stats["completed_requests"] += 1
        return web.json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": output_tokens,
                    "total_tokens": output_tokens,
                },
            }
        )

    async def _respond_stream(
        self,
        request: web.Request,
        model: str,
        output_tokens: int,
        effective_ttft_ms: float,
    ) -> web.StreamResponse:
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": _SSE_CONTENT_TYPE,
                "Cache-Control": _SSE_CACHE_CONTROL,
            },
        )
        await response.prepare(request)

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        disconnect_limit = self.config.disconnect_after_tokens

        def chunk(delta: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }

        try:
            if disconnect_limit is not None and disconnect_limit <= 0:
                self._stats["injected_disconnects"] += 1
                self._abort_connection(response, request)
                return response

            # Time To First Token: only the first token waits for the full (possibly
            # prefix-cache-accelerated) TTFT; later tokens are spaced by ITL.
            await asyncio.sleep(effective_ttft_ms / 1000.0)
            for index, text in enumerate(_token_texts(output_tokens)):
                if index > 0:
                    await asyncio.sleep(self.config.itl_ms / 1000.0)
                await self._send_frame(response, _sse_json(chunk({"content": text}, None)))
                if disconnect_limit is not None and index + 1 >= disconnect_limit:
                    # Mid-stream failure injection: drop the socket before [DONE].
                    self._stats["injected_disconnects"] += 1
                    self._abort_connection(response, request)
                    return response

            await self._send_frame(response, _sse_json(chunk({}, "stop")))
            await self._send_frame(response, _sse_data("[DONE]"))
            self._stats["completed_requests"] += 1
            await response.write_eof()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            # Client hung up first; counted, never silently rewarded as success.
            self._stats["client_disconnects"] += 1
        return response

    @staticmethod
    def _abort_connection(response: web.StreamResponse, request: web.Request) -> None:
        """Force-close the underlying TCP connection without a graceful SSE terminator."""
        response.force_close()
        transport = getattr(request, "transport", None)
        if transport is not None:
            transport.abort()
