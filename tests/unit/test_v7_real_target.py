"""Unit tests for V7A real target probing, llama-server lifecycle, and trace engine."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench.real_target import (
    LlamaServerConfig,
    LlamaServerProcess,
    build_llama_server_command,
    compute_file_sha256,
    load_trace,
    probe_target,
    resolve_openai_endpoint,
    resolve_server_root_endpoint,
    run_real_benchmark,
    write_trace,
)
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    DatasetSample,
    RequestTraceRecord,
    ScenarioConfig,
    TraceProvenance,
)

pytestmark = pytest.mark.v7_real_target


@asynccontextmanager
async def _serve(app: web.Application) -> AsyncIterator[str]:
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _sample_trace(secret: str = "") -> BenchmarkTrace:
    target_url = f"http://127.0.0.1:8099?token={secret}" if secret else "http://127.0.0.1:8099"
    report = BenchmarkReport(
        scenario=f"trace-{secret}",
        target_url=target_url,
        total_requests=1,
        completed_requests=1,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.25,
        rps=4.0,
        output_tokens_per_sec=16.0,
        ttft_ms=None,
        itl_ms=None,
        e2e_ms=None,
        errors={},
    )
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=f"trace-{secret}",
        target_url=target_url,
        provenance=TraceProvenance(
            source="measured",
            runtime="llama-server",
            model="fake-model",
            model_path="/tmp/fake.gguf",
            model_sha256="a" * 64,
            server_args={"parallel": 2},
            cache_prompt=True,
            ttft_mode="first_non_empty",
        ),
        report=report,
        requests=[
            RequestTraceRecord(
                request_id="r00",
                arrival_offset_ms=0.0,
                ok=True,
                prompt_tokens=10,
                output_tokens=4,
                cached_tokens=2,
                ttft_ms=5.0,
                first_content_ms=6.0,
                tpot_ms=1.0,
                itl_ms=[1.0, 1.0, 1.0],
                e2e_ms=12.0,
                reasoning_chunks=1,
                content_chunks=3,
                prefix_group="shared",
            )
        ],
    )


def _sse(frame: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(frame)}\n\n".encode()


def test_endpoint_resolution_sha256_and_llama_command(tmp_path: Path) -> None:
    assert (
        resolve_openai_endpoint("http://127.0.0.1:8099", "chat/completions")
        == "http://127.0.0.1:8099/v1/chat/completions"
    )
    assert (
        resolve_openai_endpoint("https://opencode.ai/zen/go/v1/", "chat/completions")
        == "https://opencode.ai/zen/go/v1/chat/completions"
    )
    assert (
        resolve_openai_endpoint("https://api.openai.com/v1", "/models")
        == "https://api.openai.com/v1/models"
    )
    assert resolve_server_root_endpoint("http://127.0.0.1:8099/v1/", "/health") == (
        "http://127.0.0.1:8099/health"
    )
    assert resolve_server_root_endpoint("http://127.0.0.1:8099", "slots") == (
        "http://127.0.0.1:8099/slots"
    )
    for bad_url in ("", "   ", "ftp://example.com", "not-a-url", " http://x", "http://"):
        with pytest.raises(ValueError):
            resolve_openai_endpoint(bad_url, "models")
    with pytest.raises(ValueError):
        resolve_openai_endpoint("http://127.0.0.1:8099", 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_server_root_endpoint("http://127.0.0.1:8099", None)  # type: ignore[arg-type]

    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"v7a-unit-test-weights")
    assert compute_file_sha256(model_path) == hashlib.sha256(
        b"v7a-unit-test-weights"
    ).hexdigest()
    with pytest.raises(FileNotFoundError):
        compute_file_sha256(tmp_path / "missing.gguf")

    config = LlamaServerConfig(
        model_path=model_path,
        host="127.0.0.1",
        port=8099,
        parallel=4,
        ctx_size=2048,
        gpu_layers=12,
        cache_prompt=False,
        slots=True,
        alias="qwen-test",
        api_key="sk-test-key",
    )
    command = build_llama_server_command(config)
    assert command == [
        "llama-server",
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        "8099",
        "-np",
        "4",
        "-c",
        "2048",
        "-ngl",
        "12",
        "--no-cache-prompt",
        "--slots",
        "--alias",
        "qwen-test",
        "--api-key",
        "sk-test-key",
    ]
    minimal = build_llama_server_command(LlamaServerConfig(model_path=model_path, slots=False))
    assert "--cache-prompt" in minimal
    assert "--no-slots" in minimal
    assert "--alias" not in minimal
    assert "--api-key" not in minimal

    invalid_configs = [
        {"port": 0},
        {"port": True},
        {"parallel": 0},
        {"ctx_size": 0},
        {"gpu_layers": -1},
        {"startup_timeout_s": 0.0},
        {"startup_timeout_s": float("nan")},
        {"cache_prompt": 1},
        {"slots": "yes"},
        {"host": ""},
        {"model_path": "   "},
    ]
    for overrides in invalid_configs:
        kwargs: dict[str, Any] = {"model_path": model_path}
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            LlamaServerConfig(**kwargs)  # type: ignore[arg-type]
    mutated = LlamaServerConfig(model_path=model_path)
    mutated.port = 0
    with pytest.raises(ValueError):
        build_llama_server_command(mutated)


async def test_probe_target_success_optional_fallbacks_and_errors() -> None:
    secret = "sk-v7a-probe-secret"
    seen_auth: list[str | None] = []
    seen_extra: list[str | None] = []

    async def handle_models(request: web.Request) -> web.Response:
        seen_auth.append(request.headers.get("Authorization"))
        seen_extra.append(request.headers.get("X-Test"))
        return web.json_response({"data": [{"id": "m-1"}, {"id": "m-2"}]})

    async def handle_health(request: web.Request) -> web.Response:
        seen_auth.append(request.headers.get("Authorization"))
        seen_extra.append(request.headers.get("X-Test"))
        return web.json_response({"status": "ok"})

    async def handle_slots(request: web.Request) -> web.Response:
        seen_auth.append(request.headers.get("Authorization"))
        seen_extra.append(request.headers.get("X-Test"))
        return web.json_response(
            [
                {"id": 0, "is_processing": False},
                {"id": 1, "state": 0, "is_processing": True},
                {"id": 2, "state": 1, "is_processing": True},
            ]
        )

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/slots", handle_slots)
    async with _serve(app) as base_url:
        info = await probe_target(
            f"{base_url}/v1/",
            api_key=secret,
            extra_headers={"Authorization": "Bearer wrong", "X-Test": "1"},
        )
    assert info.healthy is True
    assert info.models == ["m-1", "m-2"]
    assert info.runtime == "llama-server"
    assert info.slots_total == 3
    assert info.slots_idle == 2
    assert info.raw_health == {"status": "ok"}
    assert info.target_url == f"{base_url}/v1/"
    assert seen_auth == [f"Bearer {secret}"] * 3
    assert seen_extra == ["1"] * 3

    async def models_only(_request: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "cloud-model"}]})

    cloud_app = web.Application()
    cloud_app.router.add_get("/v1/models", models_only)
    async with _serve(cloud_app) as base_url:
        cloud = await probe_target(base_url)
    assert cloud.models == ["cloud-model"]
    assert cloud.runtime == "openai-compatible"
    assert cloud.raw_health is None
    assert cloud.slots_total is None and cloud.slots_idle is None

    async def fail_500(_request: web.Request) -> web.Response:
        return web.Response(status=500, text=f"upstream error {secret}")

    err_app = web.Application()
    err_app.router.add_get("/v1/models", fail_500)
    async with _serve(err_app) as base_url:
        with pytest.raises(RuntimeError) as exc_info:
            await probe_target(base_url, api_key=secret)
        assert secret not in str(exc_info.value)

    async def bad_json(_request: web.Request) -> web.Response:
        return web.Response(text="not-json", content_type="text/plain")

    bad_json_app = web.Application()
    bad_json_app.router.add_get("/v1/models", bad_json)
    async with _serve(bad_json_app) as base_url:
        with pytest.raises(ValueError):
            await probe_target(base_url)

    async def missing_data(_request: web.Request) -> web.Response:
        return web.json_response({"data": "not-a-list"})

    missing_data_app = web.Application()
    missing_data_app.router.add_get("/v1/models", missing_data)
    async with _serve(missing_data_app) as base_url:
        with pytest.raises(ValueError):
            await probe_target(base_url)

    async def bad_entry(_request: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "ok"}, {}]})

    bad_entry_app = web.Application()
    bad_entry_app.router.add_get("/v1/models", bad_entry)
    async with _serve(bad_entry_app) as base_url:
        with pytest.raises(ValueError):
            await probe_target(base_url)

    with pytest.raises(ValueError):
        await probe_target("ftp://127.0.0.1:1")
    with pytest.raises(ValueError):
        await probe_target("http://127.0.0.1:1", timeout_s=0)


_FAKE_SERVER_BODY = """
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv[1:]:
    print("llama-server fake-v9.9")
    sys.exit(0)

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

host = arg("--host")
port = int(arg("--port"))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            payload = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass

ThreadingHTTPServer((host, port), Handler).serve_forever()
"""


async def test_llama_server_process_lifecycle_and_provenance(tmp_path: Path) -> None:
    executable = _write_executable(tmp_path / "fake-llama-server", _FAKE_SERVER_BODY)
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fake-gguf-bytes")
    secret = "sk-v7a-server-secret"
    config = LlamaServerConfig(
        model_path=model_path,
        executable=str(executable),
        host="127.0.0.1",
        port=_free_port(),
        parallel=4,
        ctx_size=2048,
        gpu_layers=0,
        cache_prompt=False,
        slots=True,
        alias="qwen-fake",
        api_key=secret,
        startup_timeout_s=5.0,
    )
    async with LlamaServerProcess(config) as process:
        provenance = process.provenance
        assert provenance is not None
        assert provenance.source == "measured"
        assert provenance.runtime == "llama-server"
        assert provenance.runtime_version == "llama-server fake-v9.9"
        assert provenance.model == "qwen-fake"
        assert provenance.model_path == str(model_path)
        assert provenance.model_sha256 == hashlib.sha256(b"fake-gguf-bytes").hexdigest()
        assert provenance.cache_prompt is False
        assert provenance.server_args["parallel"] == 4
        assert provenance.server_args["ctx_size"] == 2048
        assert provenance.server_args["gpu_layers"] == 0
        assert provenance.server_args["slots"] is True
        assert provenance.server_args["alias"] == "qwen-fake"
        assert "api_key" not in provenance.server_args
        assert secret not in json.dumps(provenance.to_dict())
        assert process.base_url == f"http://127.0.0.1:{config.port}"


async def test_llama_server_process_fail_closed_on_early_exit_timeout_and_missing_bin(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"weights")

    early_exit = _write_executable(
        tmp_path / "early-exit",
        "import sys\nsys.exit(7)\n",
    )
    early_config = LlamaServerConfig(
        model_path=model_path,
        executable=str(early_exit),
        port=_free_port(),
        startup_timeout_s=2.0,
    )
    process = LlamaServerProcess(early_config)
    with pytest.raises(RuntimeError, match="exit"):
        await process.start()

    pid_file = tmp_path / "sleeper.pid"
    sleeper = _write_executable(
        tmp_path / "sleeper",
        "import os\nimport time\n"
        f"with open({str(pid_file)!r}, 'w') as handle:\n"
        "    handle.write(str(os.getpid()))\n"
        "time.sleep(30)\n",
    )
    timeout_config = LlamaServerConfig(
        model_path=model_path,
        executable=str(sleeper),
        port=_free_port(),
        startup_timeout_s=0.6,
    )
    timeout_process = LlamaServerProcess(timeout_config)
    with pytest.raises(RuntimeError, match="did not become ready"):
        await timeout_process.start()
    pid = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)

    secret = "sk-v7a-missing-secret"
    missing_path = tmp_path / f"missing-{secret}"
    missing_config = LlamaServerConfig(
        model_path=model_path,
        executable=str(missing_path),
        port=_free_port(),
        api_key=secret,
        startup_timeout_s=0.5,
    )
    with pytest.raises(RuntimeError) as exc_info:
        await LlamaServerProcess(missing_config).start()
    assert secret not in str(exc_info.value)


async def test_run_real_benchmark_reasoning_usage_payload_and_warmup() -> None:
    secret = "sk-v7a-run-secret"
    captured_headers: list[dict[str, str]] = []
    captured_bodies: list[dict[str, Any]] = []

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        captured_headers.append(dict(request.headers))
        body = await request.json()
        captured_bodies.append(body)
        response = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await response.prepare(request)
        await response.write(_sse({"choices": [{"delta": {"reasoning_content": "think"}}]}))
        await response.write(
            _sse({"choices": [{"delta": {"content": "Hello"}}]})
        )
        await response.write(_sse({"choices": [{"delta": {"content": " world"}}]}))
        await response.write(
            _sse(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 32},
                    },
                }
            )
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    async with _serve(app) as base_url:
        samples = [
            DatasetSample(
                sample_id="s-a",
                prompt="Prompt A",
                system_prompt="System A",
                prefix_group="shared",
            ),
            DatasetSample(sample_id="s-b", prompt="Prompt B", prefix_group="group-b"),
        ]
        scenario = ScenarioConfig(
            name="v7a-unit",
            model="qwen-test",
            num_requests=2,
            max_concurrency=2,
            max_tokens=8,
            timeout_s=5.0,
            warmup_requests=1,
            include_usage=False,
            extra_headers={"X-Tag": "v7a"},
        )
        trace = await run_real_benchmark(
            scenario,
            f"{base_url}/v1",
            api_key=secret,
            samples=samples,
            temperature=0.0,
            cache_prompt=False,
        )

    assert len(captured_bodies) == 3
    assert [body["messages"][-1]["content"] for body in captured_bodies] == [
        "Prompt A",
        "Prompt A",
        "Prompt B",
    ]
    assert captured_bodies[0]["messages"][0] == {"role": "system", "content": "System A"}
    assert captured_bodies[2]["messages"] == [{"role": "user", "content": "Prompt B"}]
    for header_map in captured_headers:
        assert header_map["Authorization"] == f"Bearer {secret}"
        assert header_map["X-Tag"] == "v7a"
    for body in captured_bodies:
        assert body["stream"] is True
        assert body["model"] == "qwen-test"
        assert body["max_tokens"] == 8
        assert body["stream_options"] == {"include_usage": True}
        assert body["temperature"] == 0.0
        assert body["cache_prompt"] is False

    assert trace.schema_version == "1.0"
    assert trace.scenario == "v7a-unit"
    assert trace.provenance.source == "measured"
    assert trace.provenance.ttft_mode == "first_non_empty"
    assert trace.provenance.temperature == 0.0
    assert trace.provenance.cache_prompt is False
    assert trace.provenance.model == "qwen-test"
    assert trace.report.total_requests == 2
    assert trace.report.completed_requests == 2
    assert trace.report.failed_requests == 0
    assert trace.report.error_rate == 0.0
    assert trace.report.errors == {}
    assert trace.report.ttft_ms is not None and trace.report.ttft_ms.count == 2
    assert len(trace.requests) == 2
    assert [rec.request_id for rec in trace.requests] == ["s-a", "s-b"]
    assert [rec.prefix_group for rec in trace.requests] == ["shared", "group-b"]
    for rec in trace.requests:
        assert rec.ok is True
        assert rec.arrival_offset_ms >= 0.0
        assert rec.prompt_tokens == 100
        assert rec.output_tokens == 3
        assert rec.cached_tokens == 32
        assert rec.reasoning_chunks == 1
        assert rec.content_chunks == 2
        assert rec.ttft_ms is not None and rec.first_content_ms is not None
        assert rec.ttft_ms <= rec.first_content_ms
        assert rec.tpot_ms is not None and rec.tpot_ms >= 0.0
        assert rec.e2e_ms is not None and rec.e2e_ms >= rec.first_content_ms
        assert rec.prefix_tokens is None
        assert rec.error_type is None
        assert rec.status_code == 200


async def test_run_real_benchmark_reasoning_rules_timings_fallback_and_generated_prompts() -> None:
    captured_bodies: list[dict[str, Any]] = []
    captured_paths: list[str] = []

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        captured_paths.append(request.path)
        body = await request.json()
        captured_bodies.append(body)
        prompt = body["messages"][-1]["content"]
        response = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await response.prepare(request)
        if prompt == "none":
            await response.write(
                _sse({"choices": [{"delta": {"reasoning": "think"}}]})
            )
            await response.write(_sse({"choices": [{"delta": {"content": "A"}}]}))
            await response.write(_sse({"choices": [{"delta": {"content": "B"}}]}))
            await response.write(_sse({"timings": {"cache_n": 5}}))
        elif prompt == "content-only":
            await response.write(_sse({"choices": [{"delta": {"reasoning_content": "r"}}]}))
            await response.write(_sse({"choices": [{"delta": {"content": "Hello"}}]}))
            await response.write(_sse({"choices": [{"delta": {"content": "!"}}]}))
            await response.write(
                _sse(
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                        "timings": {"cache_n": 11},
                    }
                )
            )
        else:
            await response.write(_sse({"choices": [{"delta": {"content": "ok"}}]}))
            await response.write(
                _sse({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
            )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    async with _serve(app) as base_url:
        none_sample = DatasetSample(sample_id="none-1", prompt="none", system_prompt="Sys")
        base_scenario = ScenarioConfig(
            name="rules",
            model="qwen-test",
            num_requests=1,
            max_concurrency=1,
            max_tokens=4,
            timeout_s=5.0,
        )
        default_trace = await run_real_benchmark(
            base_scenario, base_url, samples=[none_sample]
        )
        content_only_trace = await run_real_benchmark(
            base_scenario,
            base_url,
            samples=[DatasetSample(sample_id="c-1", prompt="content-only")],
            ttft_mode="content_only",
            include_usage=False,
        )
        scenario_no_usage = ScenarioConfig(
            name="generated",
            model="qwen-test",
            num_requests=2,
            max_concurrency=2,
            max_tokens=4,
            timeout_s=5.0,
            warmup_requests=1,
            prompt_chars=64,
        )
        generated_trace = await run_real_benchmark(
            scenario_no_usage,
            f"{base_url}/v1/",
            include_usage=False,
        )

    assert captured_paths[:2] == ["/v1/chat/completions", "/v1/chat/completions"]
    assert captured_paths[2:] == ["/v1/chat/completions"] * 3
    assert captured_bodies[0]["stream_options"] == {"include_usage": True}
    assert captured_bodies[0]["messages"] == [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "none"},
    ]
    assert "stream_options" not in captured_bodies[1]
    assert "stream_options" not in captured_bodies[2]

    default_rec = default_trace.requests[0]
    assert default_rec.ok is True
    assert default_rec.prompt_tokens is None
    assert default_rec.output_tokens == 3
    assert default_rec.cached_tokens == 5
    assert default_rec.reasoning_chunks == 1
    assert default_rec.content_chunks == 2
    assert default_rec.ttft_ms is not None and default_rec.first_content_ms is not None
    assert default_rec.tpot_ms is not None and default_rec.tpot_ms >= 0.0
    assert len(default_rec.itl_ms) == 2

    content_rec = content_only_trace.requests[0]
    assert content_rec.ok is True
    assert content_rec.prompt_tokens == 20
    assert content_rec.output_tokens == 5
    assert content_rec.cached_tokens == 11
    assert content_rec.reasoning_chunks == 1
    assert content_rec.content_chunks == 2
    assert content_rec.ttft_ms is not None
    assert content_rec.first_content_ms is not None
    assert content_rec.ttft_ms == pytest.approx(content_rec.first_content_ms, abs=1.5)
    assert len(content_rec.itl_ms) == 1

    assert generated_trace.report.total_requests == 2
    assert [rec.request_id for rec in generated_trace.requests] == ["r000", "r001"]
    assert all(rec.ok for rec in generated_trace.requests)
    assert captured_bodies[2]["messages"][0]["role"] == "user"
    assert captured_bodies[3]["messages"][0]["role"] == "user"
    assert captured_bodies[4]["messages"][0]["role"] == "user"


async def test_run_real_benchmark_error_isolation_and_validation() -> None:
    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        prompt = body["messages"][-1]["content"]
        if prompt == "fail-http":
            return web.Response(status=500, text="boom")
        if prompt == "fail-json":
            response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b"data: not-json\n\n")
            await response.write_eof()
            return response
        if prompt == "fail-incomplete":
            response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(_sse({"choices": [{"delta": {"content": "partial"}}]}))
            await response.write_eof()
            return response
        if prompt == "fail-payload":
            response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(
                _sse({"choices": [{"delta": {"content": "x"}}], "usage": {"completion_tokens": -1}})
            )
            await response.write_eof()
            return response
        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(_sse({"choices": [{"delta": {"content": "ok"}}]}))
        await response.write(
            _sse({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    async with _serve(app) as base_url:
        samples = [
            DatasetSample(sample_id="ok", prompt="ok", prefix_group="g"),
            DatasetSample(sample_id="http", prompt="fail-http", prefix_group="g"),
            DatasetSample(sample_id="json", prompt="fail-json", prefix_group="g"),
            DatasetSample(sample_id="incomplete", prompt="fail-incomplete", prefix_group="g"),
            DatasetSample(sample_id="payload", prompt="fail-payload", prefix_group="g"),
        ]
        scenario = ScenarioConfig(
            name="errors",
            model="qwen-test",
            num_requests=5,
            max_concurrency=5,
            max_tokens=4,
            timeout_s=5.0,
        )
        trace = await run_real_benchmark(scenario, base_url, samples=samples)

    assert trace.report.total_requests == 5
    assert trace.report.completed_requests == 1
    assert trace.report.failed_requests == 4
    assert trace.report.error_rate == pytest.approx(0.8)
    assert trace.report.errors == {
        "http_500": 1,
        "incomplete_stream": 1,
        "invalid_json": 1,
        "invalid_payload": 1,
    }
    assert trace.report.ttft_ms is not None
    assert trace.report.ttft_ms.count == 1
    by_id = {rec.request_id: rec for rec in trace.requests}
    assert by_id["ok"].ok is True
    assert by_id["ok"].output_tokens == 1
    assert by_id["http"].ok is False
    assert by_id["http"].error_type == "http_500"
    assert by_id["http"].status_code == 500
    assert by_id["http"].ttft_ms is None
    assert by_id["http"].e2e_ms is None
    assert by_id["http"].output_tokens == 0
    for rec in trace.requests[1:]:
        assert rec.ok is False
        assert rec.prefix_group == "g"
        assert rec.ttft_ms is None
        assert rec.e2e_ms is None
        assert rec.output_tokens == 0
    assert by_id["json"].error_type == "invalid_json"
    assert by_id["incomplete"].error_type == "incomplete_stream"
    assert by_id["payload"].error_type == "invalid_payload"

    sample = DatasetSample(sample_id="v", prompt="ok")
    base_scenario = ScenarioConfig(
        name="validate",
        model="qwen-test",
        num_requests=1,
        max_concurrency=1,
        max_tokens=4,
        timeout_s=1.0,
    )
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, samples=[])
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, samples=["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, ttft_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, temperature=float("nan"))
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, temperature=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, cache_prompt="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, base_url, include_usage=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await run_real_benchmark(
            ScenarioConfig(
                name="bad",
                model="qwen-test",
                num_requests=0,
                max_concurrency=1,
                max_tokens=4,
            ),
            base_url,
            samples=[sample],
        )
    with pytest.raises(ValueError):
        await run_real_benchmark(base_scenario, "ftp://127.0.0.1:1", samples=[sample])


def test_trace_write_load_redaction_and_strict_validation(tmp_path: Path) -> None:
    secret = "sk-v7a-trace-secret"
    trace = _sample_trace(secret)
    out_dir = tmp_path / "nested" / "deeper"
    out_path = out_dir / "trace.json"
    written = write_trace(trace, out_path, api_key=secret)
    assert written == out_path
    raw_text = out_path.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "***" in raw_text
    loaded = load_trace(out_path)
    assert loaded.scenario == "trace-***"
    assert loaded.report.completed_requests == 1
    assert loaded.requests[0].request_id == "r00"
    assert loaded.provenance.ttft_mode == "first_non_empty"

    plain_trace = _sample_trace()
    plain_path = write_trace(plain_trace, tmp_path / "plain.json")
    loaded_plain = load_trace(plain_path)
    assert loaded_plain.to_dict() == plain_trace.to_dict()

    bad_json_path = tmp_path / "bad.json"
    bad_json_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_trace(bad_json_path)

    list_path = tmp_path / "list.json"
    list_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_trace(list_path)

    payload = plain_trace.to_dict()
    payload["schema_version"] = "9.9"
    version_path = tmp_path / "version.json"
    version_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_trace(version_path)

    missing_payload = plain_trace.to_dict()
    del missing_payload["provenance"]
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing_payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_trace(missing_path)

    bad_ok_payload = plain_trace.to_dict()
    bad_ok_payload["requests"][0]["ok"] = "yes"
    bad_ok_path = tmp_path / "bad-ok.json"
    bad_ok_path.write_text(json.dumps(bad_ok_payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_trace(bad_ok_path)
