"""Unit tests for V1A: high-concurrency tuning, goodput rps and parameter validation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from infer_bench.metrics import aggregate_report
from infer_bench.runner import run_benchmark
from infer_bench.schemas import RequestRecord, ScenarioConfig

pytestmark = pytest.mark.t02

CHAT_PATH = "/v1/chat/completions"

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def _scenario(**overrides: object) -> ScenarioConfig:
    base: dict[str, object] = {
        "name": "v1a",
        "num_requests": 2,
        "max_concurrency": 2,
        "max_tokens": 1,
        "timeout_s": 10.0,
    }
    base.update(overrides)
    return ScenarioConfig(**base)  # type: ignore[arg-type]


def _one_token_stream() -> bytes:
    payload = {
        "id": "chatcmpl-v1a",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()


@asynccontextmanager
async def _serve(handler: Handler) -> AsyncIterator[str]:
    """Run a one-route aiohttp SSE server and yield its base URL."""
    app = web.Application()
    app.router.add_post(CHAT_PATH, handler)
    app_runner = web.AppRunner(app, access_log=None)
    await app_runner.setup()
    site = web.TCPSite(app_runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = app_runner.addresses[0][1]
        yield f"http://127.0.0.1:{port}"
    finally:
        await app_runner.cleanup()


# --------------------------------------------------------------------------- goodput rps


def test_rps_is_zero_when_every_request_failed() -> None:
    records = [RequestRecord(ok=False, error_type="timeout") for _ in range(5)]

    report = aggregate_report("all-failed", "http://target", records, duration_s=1.0)

    assert report.total_requests == 5
    assert report.completed_requests == 0
    assert report.failed_requests == 5
    assert report.error_rate == 1.0
    # Goodput口径: 5 dispatched but 0 completed => 0 req/s, never 5 req/s.
    assert report.rps == 0.0
    assert report.output_tokens_per_sec == 0.0
    assert report.ttft_ms is None
    assert report.itl_ms is None
    assert report.e2e_ms is None
    assert report.errors == {"timeout": 5}


def test_rps_and_token_rate_share_the_goodput_denominator() -> None:
    records = [
        RequestRecord(ok=True, ttft_ms=5.0, itl_ms=[], e2e_ms=10.0, output_tokens=4),
        RequestRecord(ok=False, ttft_ms=9999.0, error_type="http_503", status_code=503),
        RequestRecord(ok=False, error_type="http_503", status_code=503),
    ]

    report = aggregate_report("goodput", "http://target", records, duration_s=2.0)

    assert report.completed_requests == 1
    # 1 completed request / 2 s (not 3 / 2) and 4 good tokens / 2 s.
    assert report.rps == pytest.approx(0.5)
    assert report.output_tokens_per_sec == pytest.approx(2.0)


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize("arrival_rate", [0.0, -0.5, -10.0])
async def test_run_benchmark_rejects_non_positive_arrival_rate(arrival_rate: float) -> None:
    scenario = _scenario(arrival_rate_rps=arrival_rate)

    with pytest.raises(ValueError, match="arrival_rate_rps"):
        await run_benchmark(scenario, "http://127.0.0.1:1")


# --------------------------------------------------------------------------- connector


async def test_runner_is_not_throttled_by_the_default_connector_limit() -> None:
    """150 in-flight requests must be possible: aiohttp's default limit is 100."""
    target = 150
    state = {"current": 0, "peak": 0}
    barrier = asyncio.Event()

    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
        if state["current"] >= target:
            barrier.set()
        try:
            # Never hang the suite: with a capped connector the barrier is never reached,
            # the wait times out and the assertion below fails instead.
            await asyncio.wait_for(barrier.wait(), timeout=3.0)
        except TimeoutError:
            pass
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        try:
            await response.write(_one_token_stream())
            await response.write_eof()
        finally:
            state["current"] -= 1
        return response

    scenario = _scenario(
        name="wide",
        num_requests=target,
        max_concurrency=target,
        timeout_s=10.0,
    )

    async with _serve(handler) as base_url:
        report = await run_benchmark(scenario, base_url)

    assert report.completed_requests == target
    assert report.failed_requests == 0
    assert state["peak"] > 100
    assert state["peak"] <= target
