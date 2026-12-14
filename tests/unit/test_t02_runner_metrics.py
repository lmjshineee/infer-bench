"""Unit tests for T02: scenario loading, percentiles, SSE decoding and load runner."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp import web

from infer_bench import runner as runner_module
from infer_bench.metrics import aggregate_report, compute_latency_stats
from infer_bench.mock_server import MockSSEServer
from infer_bench.runner import SSEStreamDecoder, run_benchmark
from infer_bench.scenario import generate_prompts, load_scenario
from infer_bench.schemas import MockConfig, RequestRecord, ScenarioConfig

pytestmark = pytest.mark.t02

REPO_ROOT = Path(__file__).resolve().parents[2]
CHAT_PATH = "/v1/chat/completions"

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


# --------------------------------------------------------------------------- helpers


def _write_scenario(path: Path, **fields: Any) -> Path:
    path.write_text(yaml.safe_dump(fields, sort_keys=False), encoding="utf-8")
    return path


def _scenario(**overrides: Any) -> ScenarioConfig:
    base: dict[str, Any] = {
        "name": "unit",
        "num_requests": 2,
        "max_concurrency": 2,
        "max_tokens": 4,
        "timeout_s": 5.0,
    }
    base.update(overrides)
    return ScenarioConfig(**base)


def _token_frame(content: str) -> bytes:
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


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


# --------------------------------------------------------------------------- scenario


def test_load_scenario_reads_repo_smoke_file() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "smoke_mock.yaml")

    assert scenario.name == "smoke-mock"
    assert scenario.model == "mock-llm"
    assert scenario.num_requests == 12
    assert scenario.max_concurrency == 4
    assert scenario.arrival_rate_rps is None
    assert scenario.prompt_chars == 128
    assert scenario.shared_prefix_ratio == 0.5
    assert scenario.max_tokens == 6
    assert scenario.timeout_s == 5.0
    assert scenario.seed == 42


def test_load_scenario_applies_schema_defaults(tmp_path: Path) -> None:
    path = _write_scenario(tmp_path / "minimal.yaml", name="minimal")

    scenario = load_scenario(path)

    defaults = ScenarioConfig(name="minimal")
    assert scenario == defaults
    assert scenario.num_requests == 10
    assert scenario.max_concurrency == 4
    assert scenario.timeout_s == 10.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_requests", 0),
        ("num_requests", -3),
        ("num_requests", "12"),
        ("max_concurrency", 0),
        ("max_concurrency", -1),
        ("shared_prefix_ratio", 1.5),
        ("shared_prefix_ratio", -0.1),
        ("timeout_s", 0),
        ("timeout_s", -2.0),
        ("prompt_chars", 0),
        ("max_tokens", 0),
        ("arrival_rate_rps", 0),
        ("model", ""),
    ],
)
def test_load_scenario_rejects_invalid_values(
    tmp_path: Path, field: str, value: Any
) -> None:
    path = _write_scenario(tmp_path / "invalid.yaml", name="invalid", **{field: value})

    with pytest.raises(ValueError):
        load_scenario(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "mapping"),
        ("- 1\n- 2\n", "mapping"),
        ("model: mock-llm\n", "name"),
        ("name: x\nunknown_field: 1\n", "unknown_field"),
    ],
)
def test_load_scenario_rejects_malformed_files(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_scenario(path)


def test_load_scenario_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_scenario(tmp_path / "does-not-exist.yaml")


def test_generate_prompts_is_deterministic_and_shares_a_64_char_prefix() -> None:
    scenario = ScenarioConfig(
        name="shared", num_requests=12, prompt_chars=128, shared_prefix_ratio=0.5, seed=7
    )

    prompts = generate_prompts(scenario)

    assert prompts == generate_prompts(scenario)
    assert len(prompts) == 12
    assert [len(p) for p in prompts] == [128] * 12
    shared_prefix = prompts[0][:64]
    shared = [p for p in prompts if p.startswith(shared_prefix)]
    assert len(shared) == 6  # ceil(12 * 0.5)
    assert len({p[:64] for p in prompts[6:]}) == 6  # unique prefix per non-shared prompt
    assert all(p[:64] != shared_prefix for p in prompts[6:])


def test_generate_prompts_changes_with_seed() -> None:
    base = ScenarioConfig(name="seed", num_requests=4, prompt_chars=96, seed=1)
    other = ScenarioConfig(name="seed", num_requests=4, prompt_chars=96, seed=2)

    assert generate_prompts(base) != generate_prompts(other)


def test_generate_prompts_with_zero_ratio_has_no_shared_prefix() -> None:
    scenario = ScenarioConfig(
        name="unique", num_requests=5, prompt_chars=128, shared_prefix_ratio=0.0, seed=3
    )

    prompts = generate_prompts(scenario)

    assert len({p[:64] for p in prompts}) == 5


def test_generate_prompts_keeps_64_char_prefix_for_short_prompts() -> None:
    scenario = ScenarioConfig(
        name="short", num_requests=3, prompt_chars=16, shared_prefix_ratio=1.0, seed=5
    )

    prompts = generate_prompts(scenario)

    assert all(len(p) >= 64 for p in prompts)
    assert len({p[:64] for p in prompts}) == 1


def test_generate_prompts_oversamples_ratio_never_undersamples() -> None:
    # ceil(5 * 0.5) == 3: the shared block must cover at least the requested ratio.
    scenario = ScenarioConfig(
        name="ceil", num_requests=5, prompt_chars=128, shared_prefix_ratio=0.5, seed=11
    )

    prompts = generate_prompts(scenario)

    shared_prefix = prompts[0][:64]
    assert sum(1 for p in prompts if p.startswith(shared_prefix)) == 3


# --------------------------------------------------------------------------- metrics


def test_compute_latency_stats_returns_none_for_empty_input() -> None:
    assert compute_latency_stats([]) is None


def test_compute_latency_stats_interpolates_percentiles() -> None:
    stats = compute_latency_stats([4.0, 1.0, 3.0, 2.0])  # unsorted on purpose

    assert stats is not None
    assert stats.count == 4
    assert stats.mean == pytest.approx(2.5)
    assert stats.p50 == pytest.approx(2.5)
    assert stats.p95 == pytest.approx(3.85)
    assert stats.p99 == pytest.approx(3.97)
    assert stats.min == 1.0
    assert stats.max == 4.0


def test_compute_latency_stats_handles_single_sample() -> None:
    stats = compute_latency_stats([17.5])

    assert stats is not None
    assert stats.count == 1
    assert (stats.p50, stats.p95, stats.p99) == (17.5, 17.5, 17.5)
    assert stats.mean == 17.5


def test_aggregate_report_isolates_failed_requests_from_latency() -> None:
    records = [
        RequestRecord(ok=True, ttft_ms=10.0, itl_ms=[1.0, 2.0], e2e_ms=50.0, output_tokens=3),
        RequestRecord(ok=True, ttft_ms=20.0, itl_ms=[3.0], e2e_ms=60.0, output_tokens=2),
        # Hostile failure records: they carry latency values that must be ignored.
        RequestRecord(
            ok=False,
            ttft_ms=9999.0,
            itl_ms=[9999.0],
            e2e_ms=9999.0,
            output_tokens=99,
            error_type="http_503",
            status_code=503,
        ),
        RequestRecord(ok=False, error_type="timeout"),
    ]

    report = aggregate_report("iso", "http://target", records, duration_s=2.0)

    assert report.total_requests == 4
    assert report.completed_requests == 2
    assert report.failed_requests == 2
    assert report.error_rate == pytest.approx(0.5)
    assert report.errors == {"http_503": 1, "timeout": 1}
    assert report.ttft_ms is not None
    assert report.ttft_ms.count == 2
    assert report.ttft_ms.p50 == pytest.approx(15.0)
    assert report.ttft_ms.max == pytest.approx(20.0)
    assert report.itl_ms is not None
    assert report.itl_ms.count == 3
    assert report.itl_ms.max == pytest.approx(3.0)
    assert report.e2e_ms is not None
    assert report.e2e_ms.count == 2
    assert report.e2e_ms.max == pytest.approx(60.0)
    # Only the two successful requests contribute output tokens: 5 tokens / 2 s.
    assert report.output_tokens_per_sec == pytest.approx(2.5)
    # V1A: rps is goodput, i.e. completed_requests / duration_s (not total_requests).
    assert report.rps == pytest.approx(1.0)


def test_aggregate_report_on_empty_records_reports_zeros() -> None:
    report = aggregate_report("empty", "http://target", [], duration_s=0.0)

    assert report.total_requests == 0
    assert report.failed_requests == 0
    assert report.error_rate == 0.0
    assert report.rps == 0.0
    assert report.output_tokens_per_sec == 0.0
    assert report.ttft_ms is None
    assert report.itl_ms is None
    assert report.e2e_ms is None
    assert report.errors == {}


def test_aggregate_report_buckets_missing_error_type_as_unknown() -> None:
    report = aggregate_report(
        "unknown", "http://target", [RequestRecord(ok=False)], duration_s=1.0
    )

    assert report.errors == {"unknown": 1}
    assert report.failed_requests == 1


# --------------------------------------------------------------------------- SSE decoder


def test_sse_decoder_survives_half_lines_and_sticky_frames() -> None:
    body = (
        _token_frame("a")
        + b": keep-alive\n\n"
        + b"event: message\nid: 1\n"
        + _token_frame("bc")
        + b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        + b"data: [DONE]\n\n"
    )
    decoder = SSEStreamDecoder()

    payloads: list[str] = []
    for index in range(len(body)):  # one byte at a time: worst-case fragmentation
        payloads.extend(decoder.feed(body[index : index + 1]))

    assert payloads[-1] == "[DONE]"
    assert len(payloads) == 4
    assert json.loads(payloads[0])["choices"][0]["delta"]["content"] == "a"
    assert json.loads(payloads[1])["choices"][0]["delta"]["content"] == "bc"


def test_sse_decoder_reassembles_multibyte_characters_split_across_chunks() -> None:
    frame = json.dumps(
        {"choices": [{"index": 0, "delta": {"content": "中文"}, "finish_reason": None}]},
        ensure_ascii=False,
    ).encode()
    body = b"data: " + frame + b"\n\n"
    decoder = SSEStreamDecoder()

    payloads: list[str] = []
    for index in range(len(body)):
        payloads.extend(decoder.feed(body[index : index + 1]))

    assert len(payloads) == 1
    assert json.loads(payloads[0])["choices"][0]["delta"]["content"] == "中文"


def test_sse_decoder_accepts_crlf_and_ignores_unterminated_tail() -> None:
    decoder = SSEStreamDecoder()

    payloads = decoder.feed(b'data: {"a":1}\r\n\r\ndata: {"truncated":')

    assert payloads == ['{"a":1}']


@pytest.mark.parametrize(
    "event",
    [
        {"choices": [{"index": 0, "delta": {"content": ""}}]},
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": []},
        {"usage": {"completion_tokens": 3}},
    ],
)
def test_extract_content_returns_none_for_token_less_frames(event: dict[str, Any]) -> None:
    assert runner_module._extract_content(event) is None


@pytest.mark.parametrize(
    "event",
    [
        [1, 2, 3],
        {"choices": "nope"},
        {"choices": [{"delta": "nope"}]},
        {"choices": [{"delta": {"content": 42}}]},
    ],
)
def test_extract_content_rejects_malformed_chunks(event: Any) -> None:
    with pytest.raises(runner_module._MalformedChunkError):
        runner_module._extract_content(event)


# --------------------------------------------------------------------------- runner


async def test_runner_measures_ttft_itl_and_e2e_against_mock() -> None:
    mock_cfg = MockConfig(
        ttft_ms=40.0, itl_ms=10.0, default_output_tokens=4, prefix_cache_ttft_factor=1.0
    )
    scenario = _scenario(name="ok", num_requests=3, max_concurrency=2, max_tokens=4)

    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.total_requests == 3
    assert report.completed_requests == 3
    assert report.failed_requests == 0
    assert report.error_rate == 0.0
    assert report.errors == {}
    assert report.ttft_ms is not None
    assert 25.0 <= report.ttft_ms.p50 <= 200.0
    assert report.itl_ms is not None
    assert report.itl_ms.count == 3 * 3  # (tokens - 1) gaps per successful request
    assert 4.0 <= report.itl_ms.p50 <= 80.0
    assert report.e2e_ms is not None
    assert report.e2e_ms.p50 >= report.ttft_ms.p50
    assert report.output_tokens_per_sec > 0.0
    assert report.duration_s > 0.0


async def test_runner_counts_http_errors_without_polluting_latency() -> None:
    mock_cfg = MockConfig(ttft_ms=10.0, itl_ms=5.0, default_output_tokens=2, fail_rate=1.0)
    scenario = _scenario(name="http-errors", num_requests=3, max_concurrency=2)

    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.completed_requests == 0
    assert report.failed_requests == 3
    assert report.error_rate == 1.0
    assert report.errors == {"http_503": 3}
    assert report.ttft_ms is None
    assert report.itl_ms is None
    assert report.e2e_ms is None


async def test_runner_counts_mid_stream_disconnect_as_incomplete_stream() -> None:
    mock_cfg = MockConfig(
        ttft_ms=10.0, itl_ms=5.0, default_output_tokens=6, disconnect_after_tokens=2
    )
    scenario = _scenario(name="disconnect", num_requests=3, max_concurrency=2, max_tokens=6)

    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.completed_requests == 0
    assert report.failed_requests == 3
    assert sum(report.errors.values()) == 3
    assert set(report.errors) == {"incomplete_stream"}
    assert report.ttft_ms is None
    assert report.itl_ms is None
    assert report.e2e_ms is None


async def test_runner_counts_timeouts_as_errors() -> None:
    mock_cfg = MockConfig(ttft_ms=400.0, itl_ms=5.0, default_output_tokens=2)
    scenario = _scenario(name="timeout", num_requests=2, max_concurrency=2, timeout_s=0.1)

    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.completed_requests == 0
    assert report.failed_requests == 2
    assert report.errors == {"timeout": 2}
    assert report.ttft_ms is None
    assert report.e2e_ms is None


async def test_runner_marks_invalid_json_frames_as_invalid_json() -> None:
    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        try:
            await response.write(b'data: {"choices": [not-json}\n\ndata: [DONE]\n\n')
            await response.write_eof()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        return response

    scenario = _scenario(name="invalid-json", num_requests=2, max_concurrency=1)

    async with _serve(handler) as base_url:
        report = await run_benchmark(scenario, base_url)

    assert report.failed_requests == 2
    assert report.errors == {"invalid_json": 2}
    assert report.ttft_ms is None


async def test_runner_requires_done_frame_before_marking_success() -> None:
    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # Two tokens then a clean EOF: the stream never reached `data: [DONE]`.
        await response.write(_token_frame("x"))
        await response.write(_token_frame("y"))
        await response.write_eof()
        return response

    scenario = _scenario(name="no-done", num_requests=2, max_concurrency=1)

    async with _serve(handler) as base_url:
        report = await run_benchmark(scenario, base_url)

    assert report.completed_requests == 0
    assert report.errors == {"incomplete_stream": 2}
    # Tokens arrived, but a stream without [DONE] is a failure: no TTFT pollution.
    assert report.ttft_ms is None
    assert report.itl_ms is None


async def test_runner_never_exceeds_max_concurrency() -> None:
    state = {"current": 0, "max": 0}

    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        state["current"] += 1
        state["max"] = max(state["max"], state["current"])
        try:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await asyncio.sleep(0.05)
            await response.write(_token_frame("a"))
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        finally:
            state["current"] -= 1

    scenario = _scenario(name="concurrency", num_requests=6, max_concurrency=2)

    async with _serve(handler) as base_url:
        report = await run_benchmark(scenario, base_url)

    assert report.completed_requests == 6
    assert state["max"] == 2
    assert state["current"] == 0


async def test_runner_paces_requests_when_arrival_rate_is_set() -> None:
    mock_cfg = MockConfig(ttft_ms=1.0, itl_ms=1.0, default_output_tokens=1)
    scenario = _scenario(
        name="paced", num_requests=5, max_concurrency=5, arrival_rate_rps=20.0, timeout_s=5.0
    )

    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.completed_requests == 5
    # 4 gaps between 5 requests at 20 rps => >= 0.2 s of dispatch pacing.
    assert report.duration_s >= 0.2
