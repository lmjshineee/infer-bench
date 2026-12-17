"""Unit tests for V8A concurrency ladder collection and prefix cache A/B runner."""

from __future__ import annotations

import asyncio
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

from infer_bench.ladder_runner import (
    LADDER_SCHEMA_VERSION,
    load_ladder_manifest,
    load_ladder_traces,
    parse_ladder_concurrencies,
    run_concurrency_ladder,
    run_prefix_cache_ab,
    write_ladder_manifest,
)
from infer_bench.real_target import LlamaServerConfig, load_trace, write_trace
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    DatasetSample,
    LadderManifest,
    LadderStepEntry,
    LatencyStats,
    RequestTraceRecord,
    ScenarioConfig,
    TraceProvenance,
)

pytestmark = pytest.mark.v8_ladder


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


def _stats() -> LatencyStats:
    return LatencyStats(count=1, mean=10.0, p50=10.0, p95=10.0, p99=10.0, min=10.0, max=10.0)


def _make_trace(name: str, url: str = "http://127.0.0.1:1") -> BenchmarkTrace:
    report = BenchmarkReport(
        scenario=name,
        target_url=url,
        total_requests=1,
        completed_requests=1,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.1,
        rps=10.0,
        output_tokens_per_sec=20.0,
        ttft_ms=_stats(),
        itl_ms=_stats(),
        e2e_ms=_stats(),
        errors={},
    )
    requests = [
        RequestTraceRecord(
            request_id="r000",
            arrival_offset_ms=0.0,
            ok=True,
            prompt_tokens=16,
            output_tokens=2,
            cached_tokens=4,
            ttft_ms=10.0,
            e2e_ms=20.0,
            tpot_ms=5.0,
        )
    ]
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=name,
        target_url=url,
        provenance=TraceProvenance(
            source="measured",
            runtime="openai-compatible",
            model="mock-model",
            temperature=0.0,
            cache_prompt=False,
        ),
        report=report,
        requests=requests,
    )


def _make_manifest(trace_path: str = "steps/c1_trace.json") -> LadderManifest:
    return LadderManifest(
        schema_version=LADDER_SCHEMA_VERSION,
        scenario="demo",
        target_url="http://127.0.0.1:8099",
        concurrencies=[1],
        provenance=TraceProvenance(model="mock-model"),
        steps=[
            LadderStepEntry(
                concurrency=1,
                trace_path=trace_path,
                report_path="steps/c1_report.json",
                completed_requests=1,
                failed_requests=0,
                error_rate=0.0,
                output_tokens_per_sec=20.0,
                ttft_p95_ms=10.0,
                tpot_p50_ms=5.0,
                e2e_p95_ms=20.0,
            )
        ],
        notes=["note"],
    )


def _sse_frames(cached_tokens: int | None = None, prompt_tokens: int = 64) -> list[bytes]:
    frames = [
        {"choices": [{"delta": {"content": "hi"}}]},
        {"choices": [{"delta": {"content": "!"}}]},
    ]
    usage: dict[str, Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": 4}
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    frames.append({"choices": [], "usage": usage})
    return [f"data: {json.dumps(frame)}\n\n".encode() for frame in frames]


async def _chat_response(request: web.Request, frames: list[bytes]) -> web.StreamResponse:
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    for frame in frames:
        await resp.write(frame)
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp


# --------------------------------------------------------------------------- parsing / IO


def test_parse_ladder_concurrencies_validates_and_sorts() -> None:
    assert parse_ladder_concurrencies("8, 1, 4, 2") == [1, 2, 4, 8]
    assert parse_ladder_concurrencies([16, 2, 4]) == [2, 4, 16]
    assert parse_ladder_concurrencies((3, 1)) == [1, 3]
    assert parse_ladder_concurrencies(" 12 ") == [12]

    bad_values: list[Any] = [
        "",
        "   ",
        "0,2",
        "-1,2",
        "2,2",
        "1,foo",
        "1.0,2",
        "1,,2",
        "1,",
        [],
        [True, 2],
        [2, 2],
        [0],
        [-3],
        [1.5],
        [2.0],
        "1 2",
        None,
        b"1,2",
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            parse_ladder_concurrencies(bad)


def test_manifest_roundtrip_redacts_and_fails_closed(tmp_path: Path) -> None:
    secret = "sk-ladder-manifest-secret"
    manifest = LadderManifest(
        schema_version=LADDER_SCHEMA_VERSION,
        scenario=f"scenario-{secret}",
        target_url=f"http://127.0.0.1:8099?token={secret}",
        concurrencies=[1, 2],
        provenance=TraceProvenance(model=f"model-{secret}", server_args={"k": secret}),
        steps=[
            LadderStepEntry(
                concurrency=1,
                trace_path="steps/c1_trace.json",
                report_path="steps/c1_report.json",
                completed_requests=2,
                failed_requests=0,
                error_rate=0.0,
                output_tokens_per_sec=12.5,
                ttft_p95_ms=10.0,
                tpot_p50_ms=2.5,
                e2e_p95_ms=20.0,
            )
        ],
        notes=[f"note {secret}"],
    )
    out_path = tmp_path / "nested" / "dir" / "manifest.json"
    written = write_ladder_manifest(manifest, out_path, api_key=secret)
    assert written == out_path
    raw_text = out_path.read_text(encoding="utf-8")
    assert secret not in raw_text
    assert "***" in raw_text

    loaded = load_ladder_manifest(out_path)
    assert loaded.schema_version == LADDER_SCHEMA_VERSION
    assert loaded.scenario == "scenario-***"
    assert loaded.provenance.server_args == {"k": "***"}
    assert loaded.notes == ["note ***"]
    assert loaded.steps[0].concurrency == 1

    with pytest.raises(ValueError):
        write_ladder_manifest("not-a-manifest", tmp_path / "bad.json")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        write_ladder_manifest(manifest, tmp_path / "bad.json", api_key=123)  # type: ignore[arg-type]

    for name, content in (
        ("not_json.json", "not json"),
        ("array.json", "[]"),
        ("wrong_version.json", json.dumps({**manifest.to_dict(), "schema_version": "9.9"})),
        ("missing_prov.json", json.dumps({"schema_version": "1.0"})),
    ):
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_ladder_manifest(path)

    with pytest.raises(FileNotFoundError):
        load_ladder_manifest(tmp_path / "missing.json")


def test_load_ladder_traces_supports_relative_absolute_and_fail_closed(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rel_trace = out_dir / "steps" / "c2_trace.json"
    abs_trace = tmp_path / "abs" / "c1_trace.json"
    write_trace(_make_trace("two"), rel_trace)
    write_trace(_make_trace("one"), abs_trace)

    manifest = LadderManifest(
        schema_version=LADDER_SCHEMA_VERSION,
        scenario="demo",
        target_url="http://127.0.0.1:8099",
        concurrencies=[1, 2],
        provenance=TraceProvenance(model="mock-model"),
        steps=[
            LadderStepEntry(concurrency=2, trace_path="steps/c2_trace.json"),
            LadderStepEntry(concurrency=1, trace_path=str(abs_trace)),
        ],
    )
    manifest_path = write_ladder_manifest(manifest, out_dir / "manifest.json")
    traces = load_ladder_traces(manifest_path)
    assert list(traces.keys()) == [1, 2]
    assert traces[1].scenario == "one"
    assert traces[2].scenario == "two"

    missing_manifest = write_ladder_manifest(
        _make_manifest("steps/no_such_trace.json"),
        tmp_path / "missing_case" / "manifest.json",
    )
    with pytest.raises(FileNotFoundError):
        load_ladder_traces(missing_manifest)

    corrupt_trace = out_dir / "steps" / "corrupt.json"
    corrupt_trace.parent.mkdir(parents=True, exist_ok=True)
    corrupt_trace.write_text("{broken", encoding="utf-8")
    corrupt_manifest = write_ladder_manifest(
        _make_manifest("steps/corrupt.json"),
        out_dir / "corrupt_manifest.json",
    )
    with pytest.raises(ValueError):
        load_ladder_traces(corrupt_manifest)

    duplicate = LadderManifest(
        schema_version=LADDER_SCHEMA_VERSION,
        scenario="demo",
        target_url="http://127.0.0.1:8099",
        concurrencies=[1, 1],
        provenance=TraceProvenance(model="mock-model"),
        steps=[
            LadderStepEntry(concurrency=1, trace_path=str(abs_trace)),
            LadderStepEntry(concurrency=1, trace_path="steps/c2_trace.json"),
        ],
    )
    duplicate_manifest = write_ladder_manifest(duplicate, out_dir / "dup.json")
    with pytest.raises(ValueError):
        load_ladder_traces(duplicate_manifest)


# --------------------------------------------------------------------------- remote ladder


async def test_run_concurrency_ladder_collects_steps_and_redacts(tmp_path: Path) -> None:
    secret = "sk-v8a-ladder-secret"
    seen_cache_prompts: list[Any] = []
    seen_auth: list[str] = []

    async def handle_models(request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != f"Bearer {secret}":
            return web.json_response({"error": "unauthorized"}, status=401)
        seen_auth.append(request.headers["Authorization"])
        return web.json_response({"object": "list", "data": [{"id": "qwen-v8"}]})

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        if request.headers.get("Authorization") != f"Bearer {secret}":
            return web.json_response({"error": "unauthorized"}, status=401)
        body = await request.json()
        seen_cache_prompts.append(body.get("cache_prompt"))
        return await _chat_response(request, _sse_frames())

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)

    async with _serve(app) as base_url:
        scenario = ScenarioConfig(
            name=f"v8a-ladder-{secret}",
            model="qwen-v8",
            num_requests=3,
            max_concurrency=99,
            max_tokens=4,
            timeout_s=5.0,
        )
        samples = [
            DatasetSample(sample_id=f"s{i}", prompt=f"prompt {i}", char_len=8, bucket="short")
            for i in range(3)
        ]
        out_dir = tmp_path / "ladder"
        manifest = await run_concurrency_ladder(
            scenario,
            "4, 1, 2",
            out_dir,
            target_url=f"{base_url}?token={secret}",
            api_key=secret,
            samples=samples,
            temperature=0.0,
            cache_prompt=False,
            dataset_path="/tmp/dataset.jsonl",
        )

        assert scenario.max_concurrency == 99
        assert seen_auth == [f"Bearer {secret}"]
        assert manifest.concurrencies == [1, 2, 4]
        assert [step.concurrency for step in manifest.steps] == [1, 2, 4]
        assert [step.trace_path for step in manifest.steps] == [
            "steps/c1_trace.json",
            "steps/c2_trace.json",
            "steps/c4_trace.json",
        ]
        assert [step.report_path for step in manifest.steps] == [
            "steps/c1_report.json",
            "steps/c2_report.json",
            "steps/c4_report.json",
        ]
        assert all(flag is False for flag in seen_cache_prompts)
        assert len(seen_cache_prompts) == 9
        assert manifest.provenance.source == "measured"
        assert manifest.provenance.temperature == 0.0
        assert manifest.provenance.cache_prompt is False
        assert manifest.provenance.dataset_path == "/tmp/dataset.jsonl"
        assert manifest.scenario == "v8a-ladder-***"
        assert "***" in manifest.target_url
        assert secret not in json.dumps(manifest.to_dict())
        assert all(secret not in note for note in manifest.notes)

        manifest_path = out_dir / "manifest.json"
        assert manifest_path.is_file()
        assert secret not in manifest_path.read_text(encoding="utf-8")

        loaded = load_ladder_manifest(manifest_path)
        assert loaded.concurrencies == [1, 2, 4]
        assert loaded.steps[0].completed_requests == 3
        assert loaded.steps[0].ttft_p95_ms is not None
        assert loaded.steps[0].e2e_p95_ms is not None

        traces = load_ladder_traces(manifest_path)
        assert list(traces.keys()) == [1, 2, 4]
        for concurrency in (1, 2, 4):
            trace_file = out_dir / "steps" / f"c{concurrency}_trace.json"
            report_file = out_dir / "steps" / f"c{concurrency}_report.json"
            assert trace_file.is_file()
            assert report_file.is_file()
            trace_text = trace_file.read_text(encoding="utf-8")
            report_text = report_file.read_text(encoding="utf-8")
            assert secret not in trace_text
            assert secret not in report_text
            assert traces[concurrency].report.completed_requests == 3
            assert traces[concurrency].provenance.source == "measured"
            report_payload = json.loads(report_text)
            assert len(report_payload) == 13
            assert report_payload["total_requests"] == 3
            assert secret not in report_payload["scenario"]


async def test_run_concurrency_ladder_validates_inputs(tmp_path: Path) -> None:
    scenario = ScenarioConfig(name="validation", num_requests=1, max_concurrency=1)
    missing_model = LlamaServerConfig(model_path=tmp_path / "missing.gguf")

    with pytest.raises(ValueError):
        await run_concurrency_ladder(scenario, "1,2", tmp_path / "neither")

    with pytest.raises(ValueError):
        await run_concurrency_ladder(
            scenario,
            "1,2",
            tmp_path / "both",
            target_url="http://127.0.0.1:1",
            llama_config=missing_model,
        )

    with pytest.raises(ValueError):
        await run_concurrency_ladder(
            scenario,
            "0,1",
            tmp_path / "bad_conc",
            target_url="http://127.0.0.1:1",
        )

    with pytest.raises(ValueError):
        await run_concurrency_ladder(
            scenario,
            "1",
            tmp_path / "bad_cache",
            target_url="http://127.0.0.1:1",
            cache_prompt="yes",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError):
        await run_concurrency_ladder(
            scenario,
            "1",
            tmp_path / "bad_mode",
            target_url="http://127.0.0.1:1",
            ttft_mode="bad",
        )

    with pytest.raises(ValueError):
        await run_concurrency_ladder(
            scenario,
            "1",
            tmp_path / "bad_temp",
            target_url="http://127.0.0.1:1",
            temperature=float("nan"),
        )

    with pytest.raises(ValueError):
        await run_prefix_cache_ab(scenario, tmp_path / "ab_neither")

    with pytest.raises(ValueError):
        await run_prefix_cache_ab(
            scenario,
            tmp_path / "ab_both",
            target_url="http://127.0.0.1:1",
            llama_config=missing_model,
        )


# --------------------------------------------------------------------------- prefix cache A/B


async def test_run_prefix_cache_ab_measures_speedup_and_cache_hit_rate(tmp_path: Path) -> None:
    secret = "sk-v8a-prefix-secret"
    order: list[bool] = []

    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "qwen-v8"}]})

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        cache_prompt = bool(body.get("cache_prompt"))
        order.append(cache_prompt)
        await asyncio.sleep(0.005 if cache_prompt else 0.045)
        cached_tokens = 192 if cache_prompt else 0
        return await _chat_response(
            request, _sse_frames(cached_tokens=cached_tokens, prompt_tokens=256)
        )

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)

    async with _serve(app) as base_url:
        scenario = ScenarioConfig(
            name=f"v8a-ab-{secret}",
            model="qwen-v8",
            num_requests=4,
            max_concurrency=1,
            shared_prefix_ratio=1.0,
            max_tokens=4,
            timeout_s=5.0,
        )
        out_dir = tmp_path / "prefix_ab"
        ab = await run_prefix_cache_ab(
            scenario,
            out_dir,
            target_url=f"{base_url}?token={secret}",
            api_key=secret,
            temperature=0.0,
            dataset_path="/tmp/dataset.jsonl",
        )

        assert order == [False] * 4 + [True] * 4
        assert scenario.max_concurrency == 1
        assert ab.schema_version == LADDER_SCHEMA_VERSION
        assert ab.scenario == "v8a-ab-***"
        assert "***" in ab.target_url
        assert ab.cold_trace_path == "cold_trace.json"
        assert ab.warm_trace_path == "warm_trace.json"
        assert ab.provenance.source == "measured"
        assert ab.provenance.cache_prompt is None
        assert ab.provenance.temperature == 0.0
        assert ab.provenance.dataset_path == "/tmp/dataset.jsonl"
        assert ab.cold_ttft_p50_ms is not None and ab.warm_ttft_p50_ms is not None
        assert ab.cold_ttft_p95_ms is not None and ab.warm_ttft_p95_ms is not None
        assert ab.cold_ttft_p50_ms > ab.warm_ttft_p50_ms
        assert ab.ttft_p50_speedup is not None and ab.ttft_p50_speedup > 1.5
        assert ab.ttft_p50_reduction_pct is not None and ab.ttft_p50_reduction_pct > 30.0
        assert ab.warm_cached_tokens_total == 4 * 192
        assert ab.warm_prompt_tokens_total == 4 * 256
        assert ab.warm_cache_hit_rate == pytest.approx(0.75)
        assert secret not in json.dumps(ab.to_dict())

        cold_file = out_dir / "cold_trace.json"
        warm_file = out_dir / "warm_trace.json"
        ab_file = out_dir / "prefix_cache_ab.json"
        assert cold_file.is_file()
        assert warm_file.is_file()
        assert ab_file.is_file()
        for artifact in (cold_file, warm_file, ab_file):
            assert secret not in artifact.read_text(encoding="utf-8")

        cold_trace = load_trace(cold_file)
        warm_trace = load_trace(warm_file)
        assert cold_trace.provenance.cache_prompt is False
        assert warm_trace.provenance.cache_prompt is True
        assert cold_trace.report.completed_requests == 4
        assert warm_trace.report.completed_requests == 4
        assert [record.cached_tokens for record in warm_trace.requests] == [192] * 4
        assert [record.cached_tokens for record in cold_trace.requests] == [0] * 4


# --------------------------------------------------------------------------- managed llama-server


_FAKE_LLAMA_SERVER_BODY = """
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv[1:]:
    print("llama-server fake-v9.9")
    sys.exit(0)

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

host = arg("--host")
port = int(arg("--port"))
api_key = arg("--api-key") if "--api-key" in sys.argv else None
startup_log = STARTUP_LOG_PATH

with open(startup_log, "a", encoding="utf-8") as handle:
    handle.write(str(os.getpid()) + "\\n")

class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        if api_key is None:
            return True
        return self.headers.get("Authorization") == f"Bearer {api_key}"

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok"})
        elif self.path == "/v1/models":
            if not self._authorized():
                self.send_response(401)
                self.end_headers()
                return
            self._send_json({"object": "list", "data": [{"id": "qwen-fake"}]})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if not self._authorized():
            self.send_response(401)
            self.end_headers()
            return
        payload = json.loads(body.decode("utf-8"))
        assert payload["stream"] is True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 2}},
        ]
        for frame in frames:
            self.wfile.write(f"data: {json.dumps(frame)}\\n\\n".encode())
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass

ThreadingHTTPServer((host, port), Handler).serve_forever()
"""


async def test_run_concurrency_ladder_reuses_single_managed_llama_server(tmp_path: Path) -> None:
    secret = "sk-v8a-managed-secret"
    startup_log = tmp_path / "startup.log"
    body = _FAKE_LLAMA_SERVER_BODY.replace("STARTUP_LOG_PATH", repr(str(startup_log)))
    executable = _write_executable(tmp_path / "fake-llama-server", body)
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fake-gguf-bytes")
    config = LlamaServerConfig(
        model_path=model_path,
        executable=str(executable),
        host="127.0.0.1",
        port=_free_port(),
        parallel=2,
        ctx_size=1024,
        gpu_layers=0,
        cache_prompt=True,
        slots=True,
        alias="qwen-fake",
        api_key=secret,
        startup_timeout_s=5.0,
    )
    scenario = ScenarioConfig(
        name=f"managed-{secret}",
        model="qwen-fake",
        num_requests=2,
        max_concurrency=1,
        max_tokens=2,
        timeout_s=5.0,
    )
    samples = [
        DatasetSample(sample_id=f"m{i}", prompt=f"managed prompt {i}", char_len=16)
        for i in range(2)
    ]
    out_dir = tmp_path / "managed_ladder"
    manifest = await run_concurrency_ladder(
        scenario,
        [1, 2],
        out_dir,
        llama_config=config,
        samples=samples,
        temperature=0.0,
        cache_prompt=False,
    )

    startup_lines = startup_log.read_text(encoding="utf-8").splitlines()
    assert len(startup_lines) == 1
    assert manifest.concurrencies == [1, 2]
    assert [step.concurrency for step in manifest.steps] == [1, 2]
    assert manifest.provenance.runtime == "llama-server"
    assert manifest.provenance.runtime_version == "llama-server fake-v9.9"
    assert manifest.provenance.model == "qwen-fake"
    assert manifest.provenance.model_path == str(model_path)
    assert manifest.provenance.model_sha256 == hashlib.sha256(b"fake-gguf-bytes").hexdigest()
    assert manifest.provenance.server_args["parallel"] == 2
    assert manifest.provenance.temperature == 0.0
    assert manifest.provenance.cache_prompt is False
    assert manifest.scenario == "managed-***"
    assert manifest.target_url == f"http://{config.host}:{config.port}"
    assert secret not in json.dumps(manifest.to_dict())
    assert secret not in (out_dir / "manifest.json").read_text(encoding="utf-8")

    traces = load_ladder_traces(out_dir / "manifest.json")
    assert list(traces.keys()) == [1, 2]
    for concurrency in (1, 2):
        trace_file = out_dir / "steps" / f"c{concurrency}_trace.json"
        assert trace_file.is_file()
        assert secret not in trace_file.read_text(encoding="utf-8")
        assert traces[concurrency].report.completed_requests == 2
        assert traces[concurrency].provenance.runtime == "llama-server"
        assert traces[concurrency].provenance.cache_prompt is False

    pid = int(startup_lines[0])
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)

