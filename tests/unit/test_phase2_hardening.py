"""Regression tests for Phase 2 metric, real-target lifecycle, and 3-engine hardening."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench import engines, ladder_runner, real_target, runner, scenario
from infer_bench.schemas import ScenarioConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def _serve(app: web.Application) -> AsyncIterator[str]:
    app_runner = web.AppRunner(app, access_log=None)
    await app_runner.setup()
    site = web.TCPSite(app_runner, "127.0.0.1", 0)
    await site.start()
    port = int(app_runner.addresses[0][1])
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await app_runner.cleanup()


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_scenario_yaml(
    path: Path,
    *,
    name: str = "phase2",
    num_requests: int = 4,
    max_concurrency: int = 2,
    prompt_chars: int = 96,
    shared_prefix_ratio: float = 0.5,
    warmup_requests: int = 0,
    timeout_s: float = 5.0,
    seed: int = 123,
) -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: mock-llm",
                f"num_requests: {num_requests}",
                f"max_concurrency: {max_concurrency}",
                f"prompt_chars: {prompt_chars}",
                f"shared_prefix_ratio: {shared_prefix_ratio}",
                "max_tokens: 4",
                f"timeout_s: {timeout_s}",
                f"seed: {seed}",
                f"warmup_requests: {warmup_requests}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- 1. prompt parity


async def test_three_engines_generate_identical_prompts_and_cpp_no_expect_100(
    tmp_path: Path,
) -> None:
    rust_info = engines.discover_engine("rust", repo_root=REPO_ROOT)
    cpp_info = engines.discover_engine("cpp", repo_root=REPO_ROOT)
    assert rust_info.available and cpp_info.available

    observed: dict[str, list[tuple[dict[str, str], str]]] = {}
    current_engine = "python"

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        prompt = body["messages"][0]["content"]
        lowered_headers = {k.lower(): v for k, v in request.headers.items()}
        observed.setdefault(current_engine, []).append((lowered_headers, prompt))
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(_sse({"choices": [{"delta": {"content": "ok"}}]}))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)

    scen_path = _write_scenario_yaml(
        tmp_path / "parity.yaml",
        num_requests=6,
        max_concurrency=2,
        prompt_chars=96,
        shared_prefix_ratio=0.5,
        warmup_requests=2,
        seed=123,
    )
    scen_obj = scenario.load_scenario(scen_path)

    async with _serve(app) as base_url:
        current_engine = "python"
        py_report = await runner.run_benchmark(scen_obj, base_url)
        assert py_report.completed_requests == 6

        for eng_name, eng_info in (("rust", rust_info), ("cpp", cpp_info)):
            current_engine = eng_name
            out_path = tmp_path / f"{eng_name}.json"
            cmd = engines.build_run_command(
                eng_info,
                scenario_path=scen_path,
                target_url=base_url,
                out_path=out_path,
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await proc.communicate()
            assert proc.returncode == 0, f"{eng_name} failed: {stderr.decode()}"

    py_prompts = sorted(p for _h, p in observed["python"])
    rs_prompts = sorted(p for _h, p in observed["rust"])
    cpp_prompts = sorted(p for _h, p in observed["cpp"])
    assert py_prompts == rs_prompts == cpp_prompts

    # Also verify C++ does not emit Expect: 100-continue on POST bodies > 1 KiB.
    big_scen = _write_scenario_yaml(
        tmp_path / "big.yaml",
        num_requests=1,
        max_concurrency=1,
        prompt_chars=2048,
        shared_prefix_ratio=0.0,
    )
    observed["cpp_big"] = []
    current_engine = "cpp_big"
    async with _serve(app) as base_url:
        cmd = engines.build_run_command(
            cpp_info,
            scenario_path=big_scen,
            target_url=base_url,
            out_path=tmp_path / "cpp_big.json",
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _stdout, stderr = await proc.communicate()
        assert proc.returncode == 0, stderr.decode()
    assert len(observed["cpp_big"]) == 1
    assert "expect" not in observed["cpp_big"][0][0]


# --------------------------------------------------------------------------- 2. empty 200 / cap


async def test_empty_200_and_oversized_sse_line_across_all_three_engines(
    tmp_path: Path,
) -> None:
    rust_info = engines.discover_engine("rust", repo_root=REPO_ROOT)
    cpp_info = engines.discover_engine("cpp", repo_root=REPO_ROOT)
    assert rust_info.available and cpp_info.available

    # Unit check for Python SSEStreamDecoder cap.
    small_dec = runner.SSEStreamDecoder(max_line_bytes=32)
    with pytest.raises(runner.SSELineTooLongError):
        small_dec.feed(b"a" * 40)
    assert len(small_dec._buffer) == 0

    mode = "empty_200"
    oversized_chunk = b"data: " + (b"x" * (runner.MAX_SSE_LINE_BYTES + 128)) + b"\n"

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        if mode == "empty_200":
            return web.Response(status=200, body=b"", content_type="text/event-stream")
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(oversized_chunk)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    scen_path = _write_scenario_yaml(
        tmp_path / "edge.yaml", num_requests=1, max_concurrency=1, prompt_chars=64
    )
    scen_obj = scenario.load_scenario(scen_path)

    async with _serve(app) as base_url:
        for current_mode, expected_err in (
            ("empty_200", "incomplete_stream"),
            ("oversized", "invalid_payload"),
        ):
            mode = current_mode
            py_rep = await runner.run_benchmark(scen_obj, base_url)
            assert py_rep.failed_requests == 1
            assert py_rep.errors == {expected_err: 1}

            if current_mode == "oversized":
                trace = await real_target.run_real_benchmark(scen_obj, base_url)
                assert trace.report.errors == {"invalid_payload": 1}

            for eng_name, eng_info in (("rust", rust_info), ("cpp", cpp_info)):
                out_path = tmp_path / f"{eng_name}_{current_mode}.json"
                cmd = engines.build_run_command(
                    eng_info,
                    scenario_path=scen_path,
                    target_url=base_url,
                    out_path=out_path,
                )
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _stdout, stderr = await proc.communicate()
                assert proc.returncode == 0, f"{eng_name} ({current_mode}): {stderr.decode()}"
                data = json.loads(out_path.read_text(encoding="utf-8"))
                assert data["failed_requests"] == 1
                assert data["errors"] == {expected_err: 1}, f"{eng_name} ({current_mode})"


# --------------------------------------------------------------------------- 3. native rejections


def test_cpp_and_rust_reject_bad_url_crlf_and_extreme_timeout(tmp_path: Path) -> None:
    rust_info = engines.discover_engine("rust", repo_root=REPO_ROOT)
    cpp_info = engines.discover_engine("cpp", repo_root=REPO_ROOT)
    assert rust_info.executable and cpp_info.executable

    valid_scen = _write_scenario_yaml(tmp_path / "valid.yaml", num_requests=1, max_concurrency=1)

    bad_scheme = subprocess.run(
        [
            cpp_info.executable,
            "run",
            "--scenario",
            str(valid_scen),
            "--target",
            "file:///etc/passwd",
            "--out",
            str(tmp_path / "bad_scheme.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_scheme.returncode != 0

    bad_key = subprocess.run(
        [
            cpp_info.executable,
            "run",
            "--scenario",
            str(valid_scen),
            "--target",
            "http://127.0.0.1:1",
            "--out",
            str(tmp_path / "bad_key.json"),
            "--api-key",
            "sk-bad\r\nX-Injected: 1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_key.returncode != 0

    extreme_scen = _write_scenario_yaml(
        tmp_path / "extreme.yaml", num_requests=1, max_concurrency=1, timeout_s=1e30
    )
    rust_extreme = subprocess.run(
        [
            rust_info.executable,
            "run",
            "--scenario",
            str(extreme_scen),
            "--target",
            "http://127.0.0.1:1",
            "--out",
            str(tmp_path / "rust_extreme.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rust_extreme.returncode == 1
    assert "panicked" not in rust_extreme.stderr.lower()


# --------------------------------------------------------------------------- 4. python runner fixes


async def test_python_runner_header_dedup_and_cancellation_cleanup() -> None:
    headers = runner._request_headers(
        "sk-1",
        {"content-type": "application/custom", "Accept": "text/plain", "Authorization": "old"},
    )
    assert [k.lower() for k in headers].count("content-type") == 1
    assert [k.lower() for k in headers].count("accept") == 1
    assert headers["content-type"] == "application/custom"
    assert headers["Authorization"] == "Bearer sk-1"

    started_reqs = 0
    cancelled_reqs = 0
    all_started = asyncio.Event()

    async def slow_handler(request: web.Request) -> web.StreamResponse:
        nonlocal started_reqs, cancelled_reqs
        started_reqs += 1
        if started_reqs >= 2:
            all_started.set()
        try:
            await asyncio.sleep(10.0)
            return web.Response(status=200, body=b"data: [DONE]\n\n")
        except asyncio.CancelledError:
            cancelled_reqs += 1
            raise

    app = web.Application()
    app.router.add_post("/v1/chat/completions", slow_handler)
    scen = ScenarioConfig(name="cancel", num_requests=4, max_concurrency=2, timeout_s=15.0)
    async with _serve(app) as base_url:
        task = asyncio.create_task(runner.run_benchmark(scen, base_url))
        await asyncio.wait_for(all_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# --------------------------------------------------------------------------- 5. real_target fixes


async def test_real_target_combined_chunk_tpot_probe_and_llama_lifecycle(tmp_path: Path) -> None:
    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        prompt = body["messages"][-1]["content"]
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if prompt == "combined":
            await resp.write(
                _sse(
                    {
                        "choices": [
                            {"delta": {"reasoning_content": "think", "content": "answer"}}
                        ]
                    }
                )
            )
            await resp.write(
                _sse({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
            )
        elif prompt == "single-chunk-multi":
            await resp.write(_sse({"choices": [{"delta": {"content": "hello world"}}]}))
            await resp.write(
                _sse({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 10}})
            )
        elif prompt == "content-only-mixed":
            await resp.write(_sse({"choices": [{"delta": {"reasoning_content": "r1"}}]}))
            await resp.write(_sse({"choices": [{"delta": {"reasoning_content": "r2"}}]}))
            await resp.write(_sse({"choices": [{"delta": {"content": "c1"}}]}))
            await asyncio.sleep(0.03)
            await resp.write(_sse({"choices": [{"delta": {"content": "c2"}}]}))
            await resp.write(
                _sse({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 20}})
            )
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def handle_models(_req: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "qwen"}]})

    async def handle_health_503(_req: web.Request) -> web.Response:
        return web.json_response({"status": "loading model"}, status=503)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health_503)

    from infer_bench.schemas import DatasetSample

    async with _serve(app) as base_url:
        # probe_target marks 503 /health as healthy=False.
        info = await real_target.probe_target(base_url)
        assert info.healthy is False

        scen = ScenarioConfig(name="rt", num_requests=1, max_concurrency=1, timeout_s=5.0)
        comb = await real_target.run_real_benchmark(
            scen, base_url, samples=[DatasetSample(sample_id="c", prompt="combined")]
        )
        assert comb.requests[0].itl_ms == []
        assert comb.requests[0].tpot_ms is None

        single = await real_target.run_real_benchmark(
            scen, base_url, samples=[DatasetSample(sample_id="s", prompt="single-chunk-multi")]
        )
        assert single.requests[0].output_tokens == 10
        assert single.requests[0].tpot_ms is None

        co = await real_target.run_real_benchmark(
            scen,
            base_url,
            samples=[DatasetSample(sample_id="m", prompt="content-only-mixed")],
            ttft_mode="content_only",
        )
        # Timed content chunks = 2 (~30 ms apart), so tpot_ms must be ~30 ms, NOT 30/19 ~ 1.5 ms.
        assert co.requests[0].tpot_ms is not None
        assert co.requests[0].tpot_ms >= 20.0

        # Negative temperature rejected in both real_target and ladder_runner.
        with pytest.raises(ValueError, match=">= 0"):
            await real_target.run_real_benchmark(scen, base_url, temperature=-0.1)
        with pytest.raises(ValueError, match=">= 0"):
            await ladder_runner.run_concurrency_ladder(
                scen, [1], tmp_path / "lad", target_url=base_url, temperature=-0.1
            )

    # Port already in use fails closed before spawning llama-server.
    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"gguf")
    occupied_port = _free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", occupied_port))
        listener.listen(1)
        cfg = real_target.LlamaServerConfig(
            model_path=model_path, port=occupied_port, startup_timeout_s=1.0
        )
        with pytest.raises(RuntimeError, match="already in use"):
            await real_target.LlamaServerProcess(cfg).start()

    # Cancellation during LlamaServerProcess.start() kills the spawned child cleanly.
    pid_file = tmp_path / "child.pid"
    fake_bin = tmp_path / "fake-llama"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "sys.stderr.write('booting slow model\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)
    cancel_cfg = real_target.LlamaServerConfig(
        model_path=model_path,
        executable=str(fake_bin),
        port=_free_port(),
        startup_timeout_s=10.0,
    )
    proc_mgr = real_target.LlamaServerProcess(cancel_cfg)
    start_task = asyncio.create_task(proc_mgr.start())
    deadline = time.monotonic() + 3.0
    while not pid_file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    start_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start_task
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
