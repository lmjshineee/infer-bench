"""Unit tests for T01 Mock SSE Server (boundaries + fault injection)."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from typing import Any

import aiohttp
import pytest

from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import MockConfig

pytestmark = pytest.mark.t01

CHAT_PATH = "/v1/chat/completions"


def _payload(
    prompt: str = "hello world",
    *,
    max_tokens: Any = 4,
    stream: bool = True,
    model: str = "mock-llm",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _read_stream(
    session: aiohttp.ClientSession,
    base_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Consume an SSE response, recording per-token arrival times and terminator state."""
    result: dict[str, Any] = {
        "status": None,
        "headers": {},
        "ttft_ms": None,
        "token_gaps_ms": [],
        "tokens": [],
        "chunks": [],
        "saw_done": False,
        "saw_finish_stop": False,
        "error": None,
    }
    started = time.perf_counter()
    token_times: list[float] = []
    try:
        async with session.post(f"{base_url}{CHAT_PATH}", json=payload) as resp:
            result["status"] = resp.status
            result["headers"] = dict(resp.headers)
            if resp.status != 200:
                result["body"] = await resp.text()
                return result
            buffer = ""
            async for raw in resp.content.iter_any():
                buffer += raw.decode("utf-8")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        result["saw_done"] = True
                        continue
                    chunk = json.loads(data_str)
                    result["chunks"].append(chunk)
                    choice = chunk["choices"][0]
                    if choice.get("finish_reason") == "stop":
                        result["saw_finish_stop"] = True
                    content = choice["delta"].get("content")
                    if content:
                        token_times.append(time.perf_counter())
                        result["tokens"].append(content)
    except aiohttp.ClientError as exc:  # mid-stream abort
        result["error"] = repr(exc)
    finally:
        if token_times:
            result["ttft_ms"] = (token_times[0] - started) * 1000.0
            result["token_gaps_ms"] = [
                (later - earlier) * 1000.0
                for earlier, later in zip(token_times, token_times[1:], strict=False)
            ]
    return result


# --------------------------------------------------------------------- lifecycle


async def test_base_url_uses_ephemeral_port_when_port_is_zero() -> None:
    cfg = MockConfig(port=0, ttft_ms=1.0, itl_ms=1.0)
    server = MockSSEServer(cfg)
    await server.start()
    try:
        assert server.base_url.startswith("http://127.0.0.1:")
        bound_port = int(server.base_url.rsplit(":", 1)[1])
        assert bound_port > 0
    finally:
        await server.stop()


async def test_explicit_port_is_honoured() -> None:
    port = _free_port()
    cfg = MockConfig(port=port, ttft_ms=1.0, itl_ms=1.0)
    async with MockSSEServer(cfg) as server:
        assert server.base_url == f"http://127.0.0.1:{port}"


async def test_base_url_before_start_is_an_error() -> None:
    server = MockSSEServer(MockConfig())
    with pytest.raises(RuntimeError):
        _ = server.base_url


async def test_start_twice_raises_and_stop_is_idempotent() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0)
    server = MockSSEServer(cfg)
    await server.start()
    port = int(server.base_url.rsplit(":", 1)[1])
    with pytest.raises(RuntimeError):
        await server.start()
    await server.stop()
    await server.stop()  # second stop must not raise
    with pytest.raises(RuntimeError):
        _ = server.base_url
    # Port must be released after stop(): rebinding proves the socket was closed.
    async with MockSSEServer(MockConfig(port=port)) as rebound:
        assert rebound.base_url == f"http://127.0.0.1:{port}"


async def test_stats_expose_required_counters_before_any_request() -> None:
    async with MockSSEServer(MockConfig()) as server:
        stats = server.stats
        for key in (
            "requests_total",
            "prefix_cache_hits",
            "injected_failures",
            "injected_disconnects",
        ):
            assert key in stats
            assert stats[key] == 0
        # stats must be a snapshot, not the live internal dict.
        stats["requests_total"] = 999
        assert server.stats["requests_total"] == 0


# ------------------------------------------------------------------ SSE protocol


async def test_sse_headers_and_openai_chunk_shape() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, default_output_tokens=3)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload("hdr check", max_tokens=3))
        assert out["status"] == 200
        content_type = out["headers"].get("Content-Type", "")
        assert content_type.startswith("text/event-stream")
        assert out["headers"].get("Cache-Control") == "no-cache"
        assert out["saw_done"] is True
        assert out["saw_finish_stop"] is True
        assert len(out["tokens"]) == 3
        content_chunks = [
            chunk for chunk in out["chunks"] if chunk["choices"][0]["delta"].get("content")
        ]
        assert len(content_chunks) == 3
        for chunk in out["chunks"]:
            assert chunk["object"] == "chat.completion.chunk"
            assert chunk["id"].startswith("chatcmpl-")
            assert chunk["choices"][0]["index"] == 0


async def test_max_tokens_from_request_overrides_default() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, default_output_tokens=8)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            five = await _read_stream(session, server.base_url, _payload(max_tokens=5))
            two = await _read_stream(session, server.base_url, _payload(max_tokens=2))
        assert len(five["tokens"]) == 5
        assert len(two["tokens"]) == 2
        assert server.stats["completed_requests"] == 2


async def test_default_output_tokens_used_when_max_tokens_absent() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, default_output_tokens=3)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload(max_tokens=None))
        assert len(out["tokens"]) == 3
        assert out["saw_done"] is True


async def test_ttft_before_first_token_and_itl_between_tokens() -> None:
    cfg = MockConfig(ttft_ms=60.0, itl_ms=12.0, default_output_tokens=3)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload(max_tokens=3))
        assert out["ttft_ms"] is not None
        assert out["ttft_ms"] >= 45.0
        assert len(out["token_gaps_ms"]) == 2
        for gap in out["token_gaps_ms"]:
            assert gap >= 8.0


async def test_non_stream_request_returns_plain_json() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, default_output_tokens=2)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{server.base_url}{CHAT_PATH}", json=_payload(stream=False, max_tokens=2)
            ) as resp:
                assert resp.status == 200
                body = await resp.json()
                assert body["object"] == "chat.completion"
                assert body["usage"]["completion_tokens"] == 2
                assert body["choices"][0]["message"]["content"]
        assert server.stats["non_stream_requests"] == 1


# -------------------------------------------------------------- prefix cache


async def test_prefix_cache_hit_accelerates_repeat_prefix() -> None:
    cfg = MockConfig(
        ttft_ms=100.0,
        itl_ms=1.0,
        default_output_tokens=1,
        prefix_cache_ttft_factor=0.2,
        prefix_len=32,
    )
    shared = "shared-system-prefix-block-" * 3
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            cold = await _read_stream(
                session, server.base_url, _payload(shared + "one", max_tokens=1)
            )
            warm = await _read_stream(
                session, server.base_url, _payload(shared + "two", max_tokens=1)
            )
            other = await _read_stream(
                session, server.base_url, _payload("completely-different-prompt", max_tokens=1)
            )
        assert cold["ttft_ms"] >= 80.0
        assert warm["ttft_ms"] <= cold["ttft_ms"] * 0.6
        assert other["ttft_ms"] >= 80.0
        assert server.stats["prefix_cache_hits"] == 1


async def test_identical_short_prompt_hits_because_whole_text_is_the_prefix() -> None:
    """Pinned decision: a prompt shorter than prefix_len is keyed by its full text."""
    cfg = MockConfig(
        ttft_ms=50.0,
        itl_ms=1.0,
        default_output_tokens=1,
        prefix_len=64,
        prefix_cache_ttft_factor=0.2,
    )
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            cold = await _read_stream(session, server.base_url, _payload("short", max_tokens=1))
            warm = await _read_stream(session, server.base_url, _payload("short", max_tokens=1))
            other = await _read_stream(session, server.base_url, _payload("other", max_tokens=1))
        assert cold["ttft_ms"] >= 40.0
        assert warm["ttft_ms"] <= cold["ttft_ms"] * 0.6  # identical short prompt = full hit
        assert other["ttft_ms"] >= 40.0  # distinct short prompt = miss
        assert server.stats["prefix_cache_hits"] == 1


async def test_prefix_len_zero_disables_cache() -> None:
    cfg = MockConfig(
        ttft_ms=40.0,
        itl_ms=1.0,
        default_output_tokens=1,
        prefix_len=0,
        prefix_cache_ttft_factor=0.1,
    )
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            first = await _read_stream(
                session, server.base_url, _payload("same prompt", max_tokens=1)
            )
            second = await _read_stream(
                session, server.base_url, _payload("same prompt", max_tokens=1)
            )
        assert server.stats["prefix_cache_hits"] == 0
        assert second["ttft_ms"] >= first["ttft_ms"] * 0.7


# ------------------------------------------------------------- fault injection


async def test_fail_rate_one_returns_503_and_counts_failure() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, fail_rate=1.0)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload(max_tokens=2))
        assert out["status"] == 503
        assert json.loads(out["body"])["error"]["code"] == "mock_injected_failure"
        stats = server.stats
        assert stats["injected_failures"] == 1
        assert stats["requests_total"] == 1
        assert stats["completed_requests"] == 0


async def test_fail_rate_zero_never_injects() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, fail_rate=0.0, default_output_tokens=2)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            for _ in range(3):
                out = await _read_stream(session, server.base_url, _payload(max_tokens=2))
                assert out["status"] == 200
                assert out["saw_done"] is True
        assert server.stats["injected_failures"] == 0
        assert server.stats["completed_requests"] == 3


async def test_disconnect_injection_omits_done_and_counts() -> None:
    cfg = MockConfig(
        ttft_ms=1.0,
        itl_ms=1.0,
        default_output_tokens=6,
        disconnect_after_tokens=2,
    )
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload(max_tokens=6))
        assert out["saw_done"] is False
        assert len(out["tokens"]) <= 2
        stats = server.stats
        assert stats["injected_disconnects"] == 1
        assert stats["completed_requests"] == 0


async def test_disconnect_after_zero_tokens_sends_nothing() -> None:
    cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, disconnect_after_tokens=0)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(session, server.base_url, _payload(max_tokens=4))
        assert out["saw_done"] is False
        assert out["tokens"] == []
        assert server.stats["injected_disconnects"] == 1


# ------------------------------------------------------------ contract defence


async def test_invalid_json_body_returns_400() -> None:
    async with MockSSEServer(MockConfig()) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{server.base_url}{CHAT_PATH}",
                data=b"{not json",
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 400

            async with session.post(f"{server.base_url}{CHAT_PATH}", data=b"") as resp:
                assert resp.status == 400

            async with session.post(
                f"{server.base_url}{CHAT_PATH}",
                data=b"[1, 2, 3]",
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 400
                assert (await resp.json())["error"]["code"] == "invalid_json"
        assert server.stats["bad_requests"] == 3
        assert server.stats["completed_requests"] == 0


async def test_missing_content_type_is_still_accepted() -> None:
    async with MockSSEServer(MockConfig(ttft_ms=1.0, itl_ms=1.0)) as server:
        body = json.dumps(_payload("no content type", max_tokens=2)).encode()
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{server.base_url}{CHAT_PATH}", data=body) as resp:
                assert resp.status == 200
                text = await resp.text()
        assert "data: [DONE]" in text
        assert server.stats["completed_requests"] == 1


@pytest.mark.parametrize("bad_max_tokens", [0, -3, "many", 1.5, True, 100000])
async def test_invalid_max_tokens_returns_400(bad_max_tokens: Any) -> None:
    async with MockSSEServer(MockConfig()) as server:
        async with aiohttp.ClientSession() as session:
            out = await _read_stream(
                session, server.base_url, _payload(max_tokens=bad_max_tokens)
            )
        assert out["status"] == 400
        assert server.stats["bad_requests"] == 1


async def test_concurrent_streams_are_independent_and_counted() -> None:
    cfg = MockConfig(ttft_ms=10.0, itl_ms=2.0, default_output_tokens=2)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            results = await asyncio.gather(
                *[
                    _read_stream(session, server.base_url, _payload(f"prompt-{i}", max_tokens=2))
                    for i in range(5)
                ]
            )
        assert all(result["status"] == 200 for result in results)
        assert all(result["saw_done"] for result in results)
        assert all(len(result["tokens"]) == 2 for result in results)
        assert server.stats["requests_total"] == 5
        assert server.stats["completed_requests"] == 5
