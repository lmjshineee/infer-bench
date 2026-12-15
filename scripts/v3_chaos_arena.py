"""V3C deterministic red-team chaos mock server and cross-engine arena."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import aiohttp
from aiohttp import web

from infer_bench.engines import discover_engine
from infer_bench.schemas import BenchmarkReport, LatencyStats

ALLOWED_ENGINES: tuple[str, ...] = ("python", "rust", "cpp")
EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_INVARIANT_FAILURE = 2

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
BIND_HOST = "127.0.0.1"
SUBPROCESS_TIMEOUT_S = 30.0

SPLIT_NUM_REQUESTS = 3
SPLIT_DELTAS = ("你好🚀", " sticky-a", " sticky-b")
SPLIT_USAGE_TOKENS = 11

RATE_LIMIT_PATTERN = ("429", "200", "503", "429", "200", "503", "429", "200", "200")
RATE_LIMIT_TOKENS = ("rate-limit-token-a", "rate-limit-token-b", "rate-limit-token-c")
RATE_LIMIT_TTFT_MS = 20.0
RATE_LIMIT_ITL_MS = 10.0
RATE_LIMIT_429_COUNT = RATE_LIMIT_PATTERN.count("429")
RATE_LIMIT_503_COUNT = RATE_LIMIT_PATTERN.count("503")
RATE_LIMIT_GOOD_COUNT = RATE_LIMIT_PATTERN.count("200")

MIDSTREAM_PATTERN = (
    "incomplete_stream",
    "invalid_json",
    "invalid_payload",
    "normal",
    "incomplete_stream",
    "invalid_json",
    "invalid_payload",
    "normal",
)
MIDSTREAM_TOKENS = ("normal-token-a", "normal-token-b", "normal-token-c")
MIDSTREAM_USAGE_TOKENS = 7
MIDSTREAM_TTFT_MS = 20.0
MIDSTREAM_ITL_MS = 10.0
MIDSTREAM_INCOMPLETE_COUNT = MIDSTREAM_PATTERN.count("incomplete_stream")
MIDSTREAM_INVALID_JSON_COUNT = MIDSTREAM_PATTERN.count("invalid_json")
MIDSTREAM_INVALID_PAYLOAD_COUNT = MIDSTREAM_PATTERN.count("invalid_payload")
MIDSTREAM_NORMAL_COUNT = MIDSTREAM_PATTERN.count("normal")

WARMUP_REQUESTS = 3
WARMUP_FORMAL_REQUESTS = 4
WARMUP_API_KEY = "sk-chaos-redteam"
WARMUP_EXTRA_HEADERS = {
    "X-Tenant-Id": "chaos-arena",
    "X-Trace-Tag": "warmup-and-headers",
    "authorization": "Bearer stale-must-be-overridden",
}
WARMUP_TOKENS = ("warm-token-a", "warm-token-b")
WARMUP_TTFT_MS = 10.0
WARMUP_ITL_MS = 5.0

_DONE_FRAME = b"data: [DONE]\n\n"


def _aiohttp_version() -> tuple[int, int]:
    parts = aiohttp.__version__.split(".")[:2]
    return int(parts[0]), int(parts[1])


# aiohttp >= 3.14 flushes inside write(); older releases need drain() to avoid buffering.
_DRAIN_AFTER_WRITE = _aiohttp_version() < (3, 14)


class _UsageError(Exception):
    """argparse-level usage problem mapped to exit code 1."""


class ArenaRuntimeError(RuntimeError):
    """A parameter/environment failure mapped to exit code 1."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _UsageError(message)


def _sse_bytes(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {encoded}\n\n".encode()


def _content_frame(content: str) -> bytes:
    return _sse_bytes(
        {
            "id": "chaos-chunk",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        }
    )


def _finish_frame() -> bytes:
    return _sse_bytes(
        {
            "id": "chaos-finish",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )


def _usage_frame(completion_tokens: object) -> bytes:
    total_tokens = 12 + completion_tokens if isinstance(completion_tokens, int) else 12
    return _sse_bytes(
        {
            "id": "chaos-usage",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }
    )


async def _write_frame(response: web.StreamResponse, frame: bytes) -> bool:
    try:
        await response.write(frame)
        if _DRAIN_AFTER_WRITE:
            await response.drain()
        return True
    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
        return False


async def _finish_response(response: web.StreamResponse) -> None:
    try:
        await response.write_eof()
    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
        return


def _normalise_headers(request: web.Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_name, raw_value in request.raw_headers:
        name = raw_name.decode("latin-1").lower()
        value = raw_value.decode("latin-1")
        if name in headers:
            headers[name] = f"{headers[name]}, {value}"
        else:
            headers[name] = value
    return headers


@dataclass(slots=True)
class _ObservedRequest:
    headers: dict[str, str]
    body: dict[str, Any] | None


class ChaosSSEServer:
    """Deterministic adversarial OpenAI-compatible SSE mock server."""

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self.requests: list[_ObservedRequest] = []
        self._request_count = 0
        self._app = web.Application()
        self._app.router.add_post(CHAT_COMPLETIONS_PATH, self._handle)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None

    @property
    def base_url(self) -> str:
        if self._bound_port is None:
            raise RuntimeError("ChaosSSEServer is not running")
        return f"http://{BIND_HOST}:{self._bound_port}"

    async def start(self) -> None:
        if self._runner is not None:
            raise RuntimeError("ChaosSSEServer is already running")
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, BIND_HOST, 0)
        try:
            await site.start()
        except BaseException:
            await runner.cleanup()
            raise
        self._runner = runner
        self._site = site
        self._bound_port = self._resolve_port(runner, site)

    @staticmethod
    def _resolve_port(runner: web.AppRunner, site: web.TCPSite) -> int:
        for address in runner.addresses:
            return int(address[1])
        server = getattr(site, "_server", None)
        sockets = getattr(server, "sockets", None) or []
        if sockets:
            return int(sockets[0].getsockname()[1])
        raise RuntimeError("unable to determine chaos server port")

    async def stop(self) -> None:
        runner, self._runner = self._runner, None
        self._site = None
        self._bound_port = None
        if runner is not None:
            await runner.cleanup()

    async def __aenter__(self) -> ChaosSSEServer:
        await self.start()
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        await self.stop()

    @staticmethod
    def _stream_response() -> web.StreamResponse:
        return web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        index = self._request_count
        self._request_count += 1
        self.requests.append(_ObservedRequest(headers=_normalise_headers(request), body=None))

        raw_body = await request.read()
        try:
            decoded = raw_body.decode("utf-8")
            body = json.loads(decoded) if decoded.strip() else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            return web.json_response(
                {"error": {"message": "invalid JSON request body"}},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"error": {"message": "request body must be a JSON object"}},
                status=400,
            )
        self.requests[index].body = body

        if self.scenario == "split_utf8_and_sticky":
            return await self._respond_split_utf8(request)
        if self.scenario == "rate_limit_429_storm":
            return await self._respond_rate_limit(request, index)
        if self.scenario == "mid_stream_disconnect_and_malformed":
            return await self._respond_midstream(request, index)
        if self.scenario == "warmup_and_headers":
            return await self._respond_warmup(request, index)
        raise RuntimeError(f"unsupported chaos scenario: {self.scenario}")

    async def _respond_normal_stream(
        self,
        request: web.Request,
        *,
        tokens: tuple[str, ...],
        usage_tokens: int | None,
        ttft_ms: float,
        itl_ms: float,
    ) -> web.StreamResponse:
        response = self._stream_response()
        await response.prepare(request)
        await asyncio.sleep(ttft_ms / 1000.0)
        for index, token in enumerate(tokens):
            if index > 0:
                await asyncio.sleep(itl_ms / 1000.0)
            if not await _write_frame(response, _content_frame(token)):
                return response
        if not await _write_frame(response, _finish_frame()):
            return response
        if usage_tokens is not None and not await _write_frame(
            response, _usage_frame(usage_tokens)
        ):
            return response
        if await _write_frame(response, _DONE_FRAME):
            await _finish_response(response)
        return response

    async def _respond_split_utf8(self, request: web.Request) -> web.StreamResponse:
        response = self._stream_response()
        await response.prepare(request)
        first_frame = _content_frame(SPLIT_DELTAS[0])
        utf8_start = first_frame.index(SPLIT_DELTAS[0].encode("utf-8"))
        split_at = utf8_start + 1
        if not await _write_frame(response, first_frame[:split_at]):
            return response
        await asyncio.sleep(0.005)
        sticky_chunk = b"".join(
            (
                first_frame[split_at:],
                _content_frame(SPLIT_DELTAS[1]),
                _content_frame(SPLIT_DELTAS[2]),
                _finish_frame(),
                _usage_frame(SPLIT_USAGE_TOKENS),
                _DONE_FRAME,
            )
        )
        if await _write_frame(response, sticky_chunk):
            await _finish_response(response)
        return response

    async def _respond_rate_limit(self, request: web.Request, index: int) -> web.StreamResponse:
        mode = RATE_LIMIT_PATTERN[index % len(RATE_LIMIT_PATTERN)]
        if mode == "429":
            return web.Response(
                status=429,
                headers={"Content-Type": "text/event-stream", "Retry-After": "1"},
                body=_DONE_FRAME,
            )
        if mode == "503":
            return web.json_response(
                {"error": {"message": "chaos injected 503", "type": "chaos_error"}},
                status=503,
                headers={"Retry-After": "1"},
            )
        return await self._respond_normal_stream(
            request,
            tokens=RATE_LIMIT_TOKENS,
            usage_tokens=None,
            ttft_ms=RATE_LIMIT_TTFT_MS,
            itl_ms=RATE_LIMIT_ITL_MS,
        )

    async def _respond_midstream(self, request: web.Request, index: int) -> web.StreamResponse:
        mode = MIDSTREAM_PATTERN[index % len(MIDSTREAM_PATTERN)]
        if mode == "normal":
            return await self._respond_normal_stream(
                request,
                tokens=MIDSTREAM_TOKENS,
                usage_tokens=MIDSTREAM_USAGE_TOKENS,
                ttft_ms=MIDSTREAM_TTFT_MS,
                itl_ms=MIDSTREAM_ITL_MS,
            )

        response = self._stream_response()
        await response.prepare(request)
        if mode == "incomplete_stream":
            for token in ("partial-token-a", "partial-token-b"):
                if not await _write_frame(response, _content_frame(token)):
                    return response
                await asyncio.sleep(0.01)
            response.force_close()
            transport = getattr(request, "transport", None)
            if transport is not None:
                transport.abort()
            return response
        if mode == "invalid_json":
            if not await _write_frame(response, _content_frame("before-truncated-json")):
                return response
            await asyncio.sleep(0.005)
            truncated_json = b'data: {"id":"truncated","choices":[{"index":0,"delta":\n\n'
            if await _write_frame(response, truncated_json):
                await _finish_response(response)
            return response
        if mode == "invalid_payload":
            if not await _write_frame(response, _content_frame("before-bad-usage")):
                return response
            if not await _write_frame(response, _usage_frame("ten")):
                return response
            if await _write_frame(response, _DONE_FRAME):
                await _finish_response(response)
            return response
        raise RuntimeError(f"unsupported midstream mode: {mode}")

    async def _respond_warmup(self, request: web.Request, index: int) -> web.StreamResponse:
        if index < WARMUP_REQUESTS:
            return web.json_response(
                {"error": {"message": "chaos warmup unavailable", "type": "chaos_warmup"}},
                status=503,
            )
        return await self._respond_normal_stream(
            request,
            tokens=WARMUP_TOKENS,
            usage_tokens=None,
            ttft_ms=WARMUP_TTFT_MS,
            itl_ms=WARMUP_ITL_MS,
        )


@dataclass(slots=True)
class ScenarioDefinition:
    name: str
    num_requests: int
    max_concurrency: int
    warmup_requests: int = 0
    include_usage: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)
    api_key: str | None = None


SCENARIOS: tuple[ScenarioDefinition, ...] = (
    ScenarioDefinition(
        name="split_utf8_and_sticky",
        num_requests=SPLIT_NUM_REQUESTS,
        max_concurrency=1,
        include_usage=True,
    ),
    ScenarioDefinition(
        name="rate_limit_429_storm",
        num_requests=len(RATE_LIMIT_PATTERN),
        max_concurrency=1,
    ),
    ScenarioDefinition(
        name="mid_stream_disconnect_and_malformed",
        num_requests=len(MIDSTREAM_PATTERN),
        max_concurrency=4,
        include_usage=True,
    ),
    ScenarioDefinition(
        name="warmup_and_headers",
        num_requests=WARMUP_FORMAL_REQUESTS,
        max_concurrency=2,
        warmup_requests=WARMUP_REQUESTS,
        extra_headers=dict(WARMUP_EXTRA_HEADERS),
        api_key=WARMUP_API_KEY,
    ),
)


@dataclass(slots=True)
class _ScenarioResult:
    passed: bool
    failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failures": list(self.failures)}


def _render_scenario_yaml(definition: ScenarioDefinition) -> str:
    lines = [
        f"name: {definition.name}",
        "model: mock-llm",
        f"num_requests: {definition.num_requests}",
        f"max_concurrency: {definition.max_concurrency}",
        "prompt_chars: 128",
        "shared_prefix_ratio: 0.0",
        "max_tokens: 8",
        "timeout_s: 10.0",
        "seed: 42",
        f"warmup_requests: {definition.warmup_requests}",
        f"include_usage: {'true' if definition.include_usage else 'false'}",
    ]
    if definition.extra_headers:
        lines.append("extra_headers:")
        for header_name, header_value in definition.extra_headers.items():
            lines.append(f"  {header_name}: {json.dumps(header_value)}")
    return "\n".join(lines) + "\n"


def _server_audit_failures(definition: ScenarioDefinition, server: ChaosSSEServer) -> list[str]:
    failures: list[str] = []
    expected_total = definition.warmup_requests + definition.num_requests
    received = len(server.requests)
    if received != expected_total:
        failures.append(f"server received {received} requests, expected {expected_total}")

    if definition.name == "split_utf8_and_sticky":
        for index, observed in enumerate(server.requests, start=1):
            stream_options = None if observed.body is None else observed.body.get("stream_options")
            if stream_options != {"include_usage": True}:
                failures.append(
                    f"server: request {index} stream_options={stream_options!r}, "
                    "expected {'include_usage': True}"
                )
    elif definition.name == "warmup_and_headers":
        expected_auth = f"Bearer {definition.api_key}" if definition.api_key else None
        for index, observed in enumerate(server.requests, start=1):
            if expected_auth is not None:
                actual_auth = observed.headers.get("authorization")
                if actual_auth != expected_auth:
                    failures.append(
                        f"server: request {index} Authorization={actual_auth!r}, "
                        f"expected {expected_auth!r}"
                    )
            for header_name, expected_value in definition.extra_headers.items():
                if header_name.lower() == "authorization":
                    continue
                actual_value = observed.headers.get(header_name.lower())
                if actual_value != expected_value:
                    failures.append(
                        f"server: request {index} header {header_name}={actual_value!r}, "
                        f"expected {expected_value!r}"
                    )
    return failures


def _differs(actual: float, expected: float, tolerance: float) -> bool:
    return not math.isfinite(actual) or abs(actual - expected) > tolerance


def _check_totals(
    report: BenchmarkReport,
    failures: list[str],
    *,
    total: int,
    completed: int,
    failed: int,
) -> None:
    for label, actual, expected in (
        ("total_requests", report.total_requests, total),
        ("completed_requests", report.completed_requests, completed),
        ("failed_requests", report.failed_requests, failed),
    ):
        if actual != expected:
            failures.append(f"{label}={actual}, expected {expected}")
    expected_error_rate = failed / total if total else 0.0
    if _differs(report.error_rate, expected_error_rate, 1e-6):
        failures.append(f"error_rate={report.error_rate:.6f}, expected {expected_error_rate:.6f}")


def _check_errors(
    report: BenchmarkReport,
    failures: list[str],
    *,
    expected: dict[str, int],
    absent: tuple[str, ...] = (),
) -> None:
    for kind in absent:
        count = report.errors.get(kind, 0)
        if count:
            failures.append(f"errors[{kind}]={count}, expected 0")
    for kind, expected_count in expected.items():
        actual = report.errors.get(kind, 0)
        if actual != expected_count:
            failures.append(f"errors[{kind}]={actual}, expected {expected_count}")
    for kind, actual in sorted(report.errors.items()):
        if kind in expected or kind in absent:
            continue
        if actual:
            failures.append(f"unexpected error {kind}={actual}, expected 0")


def _check_latency(
    failures: list[str],
    name: str,
    stats: LatencyStats | None,
    *,
    expected_count: int,
    min_ms: float | None = None,
) -> None:
    if stats is None:
        failures.append(f"{name} is None, expected count={expected_count}")
        return
    if stats.count != expected_count:
        failures.append(f"{name}.count={stats.count}, expected {expected_count}")
    values = (stats.mean, stats.p50, stats.p95, stats.p99, stats.min, stats.max)
    if not all(math.isfinite(value) for value in values):
        failures.append(f"{name} contains non-finite values")
        return
    if stats.min < 0.0:
        failures.append(f"{name}.min={stats.min:.2f}ms is negative")
        return
    if not (stats.min <= stats.p50 <= stats.p95 <= stats.p99 <= stats.max):
        failures.append(f"{name} percentiles are not monotonic")
    if min_ms is not None and stats.min < min_ms:
        failures.append(
            f"{name}.min={stats.min:.2f}ms < {min_ms:.2f}ms "
            "(failed or warmup requests leaked into successful latency stats)"
        )


def _check_token_total(
    report: BenchmarkReport,
    failures: list[str],
    expected: float,
    *,
    detail: str,
) -> None:
    if not math.isfinite(report.duration_s) or report.duration_s <= 0.0:
        failures.append("duration_s must be > 0 to verify output token count")
        return
    actual = report.output_tokens_per_sec * report.duration_s
    if _differs(actual, expected, 0.05):
        failures.append(f"output_tokens={actual:.3f}, expected {expected:.3f} ({detail})")


def _check_goodput_rps(report: BenchmarkReport, failures: list[str]) -> None:
    if not math.isfinite(report.duration_s) or report.duration_s <= 0.0:
        failures.append("duration_s must be > 0 to verify rps goodput")
        return
    implied = report.rps * report.duration_s
    if _differs(implied, float(report.completed_requests), 0.05):
        failures.append(
            f"rps is not goodput: rps*duration_s={implied:.3f}, "
            f"expected completed_requests={report.completed_requests} "
            f"(total_requests={report.total_requests})"
        )


def _evaluate_split_utf8(report: BenchmarkReport) -> list[str]:
    failures: list[str] = []
    _check_totals(
        report,
        failures,
        total=SPLIT_NUM_REQUESTS,
        completed=SPLIT_NUM_REQUESTS,
        failed=0,
    )
    _check_errors(
        report,
        failures,
        expected={},
        absent=("invalid_json", "invalid_payload"),
    )
    _check_latency(
        failures,
        "ttft_ms",
        report.ttft_ms,
        expected_count=SPLIT_NUM_REQUESTS,
    )
    _check_latency(
        failures,
        "itl_ms",
        report.itl_ms,
        expected_count=SPLIT_NUM_REQUESTS * (len(SPLIT_DELTAS) - 1),
    )
    _check_latency(
        failures,
        "e2e_ms",
        report.e2e_ms,
        expected_count=SPLIT_NUM_REQUESTS,
    )
    _check_token_total(
        report,
        failures,
        float(SPLIT_NUM_REQUESTS * SPLIT_USAGE_TOKENS),
        detail=(
            f"usage.completion_tokens={SPLIT_USAGE_TOKENS} across {SPLIT_NUM_REQUESTS} requests"
        ),
    )
    _check_goodput_rps(report, failures)
    return failures


def _evaluate_rate_limit(report: BenchmarkReport) -> list[str]:
    failures: list[str] = []
    failed = RATE_LIMIT_429_COUNT + RATE_LIMIT_503_COUNT
    _check_totals(
        report,
        failures,
        total=len(RATE_LIMIT_PATTERN),
        completed=RATE_LIMIT_GOOD_COUNT,
        failed=failed,
    )
    _check_errors(
        report,
        failures,
        expected={"http_429": RATE_LIMIT_429_COUNT, "http_503": RATE_LIMIT_503_COUNT},
    )
    _check_latency(
        failures,
        "ttft_ms",
        report.ttft_ms,
        expected_count=RATE_LIMIT_GOOD_COUNT,
        min_ms=5.0,
    )
    _check_latency(
        failures,
        "itl_ms",
        report.itl_ms,
        expected_count=RATE_LIMIT_GOOD_COUNT * (len(RATE_LIMIT_TOKENS) - 1),
        min_ms=2.0,
    )
    _check_latency(
        failures,
        "e2e_ms",
        report.e2e_ms,
        expected_count=RATE_LIMIT_GOOD_COUNT,
        min_ms=15.0,
    )
    _check_token_total(
        report,
        failures,
        float(RATE_LIMIT_GOOD_COUNT * len(RATE_LIMIT_TOKENS)),
        detail="only successful 200 streams may contribute tokens",
    )
    _check_goodput_rps(report, failures)
    return failures


def _evaluate_midstream(report: BenchmarkReport) -> list[str]:
    failures: list[str] = []
    failed = (
        MIDSTREAM_INCOMPLETE_COUNT + MIDSTREAM_INVALID_JSON_COUNT + MIDSTREAM_INVALID_PAYLOAD_COUNT
    )
    _check_totals(
        report,
        failures,
        total=len(MIDSTREAM_PATTERN),
        completed=MIDSTREAM_NORMAL_COUNT,
        failed=failed,
    )
    _check_errors(
        report,
        failures,
        expected={
            "incomplete_stream": MIDSTREAM_INCOMPLETE_COUNT,
            "invalid_json": MIDSTREAM_INVALID_JSON_COUNT,
            "invalid_payload": MIDSTREAM_INVALID_PAYLOAD_COUNT,
        },
    )
    _check_latency(
        failures,
        "ttft_ms",
        report.ttft_ms,
        expected_count=MIDSTREAM_NORMAL_COUNT,
        min_ms=5.0,
    )
    _check_latency(
        failures,
        "itl_ms",
        report.itl_ms,
        expected_count=MIDSTREAM_NORMAL_COUNT * (len(MIDSTREAM_TOKENS) - 1),
        min_ms=2.0,
    )
    _check_latency(
        failures,
        "e2e_ms",
        report.e2e_ms,
        expected_count=MIDSTREAM_NORMAL_COUNT,
        min_ms=15.0,
    )
    _check_token_total(
        report,
        failures,
        float(MIDSTREAM_NORMAL_COUNT * MIDSTREAM_USAGE_TOKENS),
        detail="only completed normal streams may contribute tokens",
    )
    _check_goodput_rps(report, failures)
    return failures


def _evaluate_warmup(report: BenchmarkReport) -> list[str]:
    failures: list[str] = []
    _check_totals(
        report,
        failures,
        total=WARMUP_FORMAL_REQUESTS,
        completed=WARMUP_FORMAL_REQUESTS,
        failed=0,
    )
    _check_errors(report, failures, expected={})
    _check_latency(
        failures,
        "ttft_ms",
        report.ttft_ms,
        expected_count=WARMUP_FORMAL_REQUESTS,
        min_ms=2.0,
    )
    _check_latency(
        failures,
        "itl_ms",
        report.itl_ms,
        expected_count=WARMUP_FORMAL_REQUESTS * (len(WARMUP_TOKENS) - 1),
        min_ms=1.0,
    )
    _check_latency(
        failures,
        "e2e_ms",
        report.e2e_ms,
        expected_count=WARMUP_FORMAL_REQUESTS,
        min_ms=5.0,
    )
    _check_token_total(
        report,
        failures,
        float(WARMUP_FORMAL_REQUESTS * len(WARMUP_TOKENS)),
        detail="warmup requests must not contribute tokens",
    )
    _check_goodput_rps(report, failures)
    return failures


_EVALUATORS = {
    "split_utf8_and_sticky": _evaluate_split_utf8,
    "rate_limit_429_storm": _evaluate_rate_limit,
    "mid_stream_disconnect_and_malformed": _evaluate_midstream,
    "warmup_and_headers": _evaluate_warmup,
}


def _one_line(text: str, limit: int = 500) -> str:
    compact = " | ".join(line.strip() for line in text.splitlines() if line.strip())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _redact_secret(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def _evaluate_engine_output(
    definition: ScenarioDefinition,
    returncode: int,
    stdout_b: bytes,
    stderr_b: bytes,
    report_path: Path,
) -> list[str]:
    if returncode != 0:
        detail = _one_line(
            stderr_b.decode("utf-8", errors="replace").strip()
            or stdout_b.decode("utf-8", errors="replace").strip()
            or "no output"
        )
        detail = _redact_secret(detail, definition.api_key)
        return [f"engine exited with code {returncode}: {detail}"]
    if not report_path.is_file():
        return [f"engine exited 0 but did not write report {report_path.name}"]
    try:
        raw = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ArenaRuntimeError(f"cannot read report {report_path}: {exc}") from exc
    try:
        report = BenchmarkReport.from_dict(json.loads(raw))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        return [f"invalid BenchmarkReport: {exc}"]
    return _EVALUATORS[definition.name](report)


async def _run_engine_scenario(
    definition: ScenarioDefinition,
    engine: str,
    scenario_path: Path,
    temp_root: Path,
) -> _ScenarioResult:
    report_path = temp_root / f"{definition.name}-{engine}.json"
    async with ChaosSSEServer(definition.name) as server:
        cmd = [
            sys.executable,
            "-m",
            "infer_bench.cli",
            "run",
            "--engine",
            engine,
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--out",
            str(report_path),
        ]
        if definition.api_key:
            cmd.extend(["--api-key", definition.api_key])
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise ArenaRuntimeError(
                f"cannot launch infer-bench CLI for engine '{engine}': {exc}"
            ) from exc

        try:
            async with asyncio.timeout(SUBPROCESS_TIMEOUT_S):
                stdout_b, stderr_b = await proc.communicate()
        except TimeoutError:
            proc.kill()
            await proc.wait()
            failures = [f"engine subprocess timed out after {SUBPROCESS_TIMEOUT_S:.0f}s"]
            failures.extend(_server_audit_failures(definition, server))
            return _ScenarioResult(passed=False, failures=failures)

        assert proc.returncode is not None
        failures = _evaluate_engine_output(
            definition, proc.returncode, stdout_b, stderr_b, report_path
        )
        failures.extend(_server_audit_failures(definition, server))
    return _ScenarioResult(passed=not failures, failures=failures)


async def run_arena(engines: list[str]) -> dict[str, Any]:
    results: dict[str, dict[str, _ScenarioResult]] = {}
    with tempfile.TemporaryDirectory(prefix="v3-chaos-arena-") as temp_dir:
        temp_root = Path(temp_dir)
        for definition in SCENARIOS:
            scenario_path = temp_root / f"{definition.name}.yaml"
            scenario_path.write_text(_render_scenario_yaml(definition), encoding="utf-8")
            per_engine: dict[str, _ScenarioResult] = {}
            for engine in engines:
                per_engine[engine] = await _run_engine_scenario(
                    definition, engine, scenario_path, temp_root
                )
            results[definition.name] = per_engine

    scenarios_payload = {
        scenario: {engine: results[scenario][engine].to_dict() for engine in engines}
        for scenario in results
    }
    passed = all(
        entry["passed"]
        for per_engine in scenarios_payload.values()
        for entry in per_engine.values()
    )
    return {
        "passed": passed,
        "engines": list(engines),
        "scenarios": scenarios_payload,
    }


def _parse_engines(raw: str) -> list[str]:
    choices = ", ".join(ALLOWED_ENGINES)
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"--engines must be a comma-separated list of: {choices}")
    invalid = [part for part in parts if part not in ALLOWED_ENGINES]
    if invalid:
        rendered = ", ".join(repr(part) for part in invalid)
        raise ValueError(f"unknown engine(s) {rendered}; expected one of: {choices}")
    return list(dict.fromkeys(parts))


def _ensure_engines_available(engines: list[str]) -> None:
    for name in engines:
        info = discover_engine(name)
        if not info.available or "run" not in info.modes:
            hint = f"; build it with: {info.build_hint}" if info.build_hint else ""
            raise ArenaRuntimeError(
                f"engine '{name}' is unavailable or does not support run mode{hint}"
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ArenaRuntimeError(f"cannot write JSON report to {path}: {exc}") from exc


def _print_matrix(payload: dict[str, Any], *, json_out: Path | None = None) -> None:
    engines: list[str] = payload["engines"]
    scenarios: dict[str, dict[str, dict[str, Any]]] = payload["scenarios"]
    scenario_width = max(len(name) for name in scenarios) + 2
    engine_width = max(10, max(len(engine) for engine in engines) + 2)
    width = scenario_width + engine_width * len(engines)

    print("V3C Red-Team Chaos Arena (scenario × engine)")
    print("=" * width)
    header = f"{'scenario':<{scenario_width}}" + "".join(
        f"{engine:<{engine_width}}" for engine in engines
    )
    print(header)
    print("-" * width)
    for scenario, per_engine in scenarios.items():
        row = f"{scenario:<{scenario_width}}"
        for engine in engines:
            status = "PASS" if per_engine[engine]["passed"] else "FAIL"
            row += f"{status:<{engine_width}}"
        print(row)
    for scenario, per_engine in scenarios.items():
        for engine in engines:
            result = per_engine[engine]
            if result["passed"]:
                continue
            print(f"\n[FAIL] {scenario} × {engine}")
            for failure in result["failures"]:
                print(f"  - {failure}")
    print()
    if payload["passed"]:
        print(f"Overall: PASS ({len(engines)} engine(s), {len(scenarios)} scenarios)")
    else:
        print("Overall: FAIL")
    if json_out is not None:
        print(f"result written to: {json_out}")


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="v3_chaos_arena.py",
        description="Run deterministic red-team chaos scenarios against infer-bench engines.",
    )
    parser.add_argument(
        "--engines",
        default="python",
        help="comma-separated engines in order (default: python; choices: python,rust,cpp)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path to write the JSON result object",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        engines = _parse_engines(args.engines)
    except (_UsageError, ValueError) as exc:
        parser.print_usage(sys.stderr)
        print(f"v3-chaos-arena: error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    try:
        _ensure_engines_available(engines)
        payload = asyncio.run(run_arena(engines))
        if args.json_out is not None:
            _write_json(args.json_out, payload)
    except (ArenaRuntimeError, OSError) as exc:
        print(f"v3-chaos-arena: error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    _print_matrix(payload, json_out=args.json_out)
    return EXIT_OK if payload["passed"] else EXIT_INVARIANT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
