"""Locked adversarial acceptance tests for infer-bench v3.

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
from aiohttp import web

from infer_bench import cli
from infer_bench.engines import discover_engine
from infer_bench.schemas import BenchmarkReport

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sse_bytes(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {encoded}\n\n".encode()


class _V3ContractServer:
    """Deterministic stub server verifying v3 warmup, headers, usage, 429, and split UTF-8."""

    def __init__(self, *, warmup_count: int, malformed_usage: bool = False) -> None:
        self.warmup_count = warmup_count
        self.malformed_usage = malformed_usage
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self._app = web.Application()
        self._app.router.add_post("/v1/chat/completions", self._handle)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._port: int | None = None

    @property
    def base_url(self) -> str:
        assert self._port is not None
        return f"http://127.0.0.1:{self._port}"

    async def __aenter__(self) -> _V3ContractServer:
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        assert self._site._server is not None
        self._port = int(self._site._server.sockets[0].getsockname()[1])
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        idx = len(self.requests)
        headers = {k.lower(): v for k, v in request.headers.items()}
        body = json.loads(await request.read())
        self.requests.append((headers, body))

        if self.malformed_usage:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            await resp.write(
                _sse_bytes(
                    {
                        "id": "m1",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": {"content": "hi"}, "finish_reason": None}
                        ],
                    }
                )
            )
            await resp.write(
                _sse_bytes(
                    {
                        "id": "m2",
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": {"completion_tokens": "ten"},
                    }
                )
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        if idx < self.warmup_count:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            await resp.write(
                _sse_bytes(
                    {
                        "id": "w1",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": {"content": "warm"}, "finish_reason": None}
                        ],
                    }
                )
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        if idx == self.warmup_count:
            # Adversarial 429: includes a [DONE] frame in the body to ensure HTTP status wins.
            return web.Response(
                status=429,
                headers={"Retry-After": "1", "Content-Type": "text/event-stream"},
                text="data: [DONE]\n\n",
            )

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(request)
        utf8_frame = _sse_bytes(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "你好🚀"}, "finish_reason": None}],
            }
        )
        split_at = utf8_frame.index("你好".encode()) + 2
        await resp.write(utf8_frame[:split_at])
        await asyncio.sleep(0.002)
        await resp.write(utf8_frame[split_at:])
        await asyncio.sleep(0.002)
        await resp.write(
            _sse_bytes(
                {
                    "id": "c2",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": " end"}, "finish_reason": None}],
                }
            )
        )
        await resp.write(
            _sse_bytes(
                {
                    "id": "c3",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
                }
            )
        )
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


async def _run_cli_subprocess(*args: str) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "infer_bench.cli",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    assert proc.returncode is not None
    return (
        proc.returncode,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _assert_engine_passes_v3_contract(engine_name: str, tmp_path: Path) -> None:
    if engine_name in ("rust", "cpp"):
        info = discover_engine(engine_name)
        assert info.available and info.executable, (
            f"engine '{engine_name}' binary not built ({info.build_hint})"
        )

    scenario_path = tmp_path / f"{engine_name}_v3.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                f"name: v3-{engine_name}",
                "model: mock-llm",
                "num_requests: 4",
                "max_concurrency: 1",
                "max_tokens: 4",
                "timeout_s: 5.0",
                "warmup_requests: 2",
                "include_usage: true",
                "extra_headers:",
                "  X-Tenant-Id: bench-v3",
                "  X-Trace-Tag: real-target",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / f"{engine_name}_report.json"

    async with _V3ContractServer(warmup_count=2) as server:
        code, stdout, stderr = await _run_cli_subprocess(
            "run",
            "--engine",
            engine_name,
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--out",
            str(out_json),
            "--api-key",
            "sk-v3-secret",
        )
        assert code == 0, f"{engine_name}: stdout={stdout}\nstderr={stderr}"
        assert len(server.requests) == 6
        for headers, body in server.requests:
            assert headers.get("authorization") == "Bearer sk-v3-secret"
            assert headers.get("x-tenant-id") == "bench-v3"
            assert headers.get("x-trace-tag") == "real-target"
            assert body.get("stream_options") == {"include_usage": True}

    report = BenchmarkReport.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert report.total_requests == 4
    assert report.completed_requests == 3
    assert report.failed_requests == 1
    assert report.errors == {"http_429": 1}
    assert report.ttft_ms is not None and report.ttft_ms.count == 3
    assert report.e2e_ms is not None and report.e2e_ms.count == 3
    # 3 completed requests x 10 completion_tokens = 30 (NOT 3 x 2 delta chunks = 6).
    assert abs(report.output_tokens_per_sec * report.duration_s - 30.0) <= 0.5

    # Malformed usage must classify as invalid_payload rather than succeeding.
    malformed_yaml = tmp_path / f"{engine_name}_malformed_usage.yaml"
    malformed_yaml.write_text(
        "\n".join(
            [
                f"name: v3-{engine_name}-bad-usage",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 1",
                "max_tokens: 4",
                "timeout_s: 5.0",
                "warmup_requests: 0",
                "include_usage: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    malformed_out = tmp_path / f"{engine_name}_malformed.json"
    async with _V3ContractServer(warmup_count=0, malformed_usage=True) as bad_server:
        code_bad, out_bad, err_bad = await _run_cli_subprocess(
            "run",
            "--engine",
            engine_name,
            "--scenario",
            str(malformed_yaml),
            "--target",
            bad_server.base_url,
            "--out",
            str(malformed_out),
        )
        assert code_bad == 0, f"{engine_name}: stdout={out_bad}\nstderr={err_bad}"

    malformed_report = BenchmarkReport.from_dict(
        json.loads(malformed_out.read_text(encoding="utf-8"))
    )
    assert malformed_report.completed_requests == 0
    assert malformed_report.failed_requests == 2
    assert malformed_report.errors == {"invalid_payload": 2}
    assert malformed_report.ttft_ms is None

    # Invalid v3 YAML must fail cleanly with exit code 1 (including directly on native binaries).
    invalid_yaml = tmp_path / f"{engine_name}_invalid.yaml"
    invalid_yaml.write_text("name: bad\nwarmup_requests: -1\n", encoding="utf-8")
    assert (
        cli.main(
            [
                "run",
                "--engine",
                engine_name,
                "--scenario",
                str(invalid_yaml),
                "--target",
                "http://127.0.0.1:1",
                "--out",
                str(tmp_path / "never.json"),
            ]
        )
        == 1
    )
    if engine_name in ("rust", "cpp"):
        info = discover_engine(engine_name)
        assert info.executable is not None
        for bad_content in (
            "name: bad\nwarmup_requests: -1\n",
            'name: bad\ninclude_usage: "yes"\n',
        ):
            native_bad = tmp_path / f"{engine_name}_native_bad.yaml"
            native_bad.write_text(bad_content, encoding="utf-8")
            proc = await asyncio.create_subprocess_exec(
                info.executable,
                "run",
                "--scenario",
                str(native_bad),
                "--target",
                "http://127.0.0.1:1",
                "--out",
                str(tmp_path / "never_native.json"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()
            assert proc.returncode == 1


@pytest.mark.v3_py
async def test_v3_python_real_target_contract(tmp_path: Path) -> None:
    await _assert_engine_passes_v3_contract("python", tmp_path)


@pytest.mark.v3_rust
async def test_v3_rust_real_target_contract(tmp_path: Path) -> None:
    await _assert_engine_passes_v3_contract("rust", tmp_path)


@pytest.mark.v3_cpp
async def test_v3_cpp_real_target_contract(tmp_path: Path) -> None:
    await _assert_engine_passes_v3_contract("cpp", tmp_path)


@pytest.mark.v3_chaos
async def test_v3_chaos_arena_cli_and_report_contract(tmp_path: Path) -> None:
    arena_script = REPO_ROOT / "scripts" / "v3_chaos_arena.py"
    assert arena_script.is_file(), f"missing chaos arena script: {arena_script}"

    json_out = tmp_path / "chaos_report.json"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(arena_script),
        "--engines",
        "python",
        "--json-out",
        str(json_out),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    assert proc.returncode == 0, (
        f"stdout={stdout_b.decode('utf-8', errors='replace')}\n"
        f"stderr={stderr_b.decode('utf-8', errors='replace')}"
    )
    assert json_out.is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["engines"] == ["python"]
    scenarios = payload["scenarios"]
    for required in (
        "split_utf8_and_sticky",
        "rate_limit_429_storm",
        "mid_stream_disconnect_and_malformed",
        "warmup_and_headers",
    ):
        assert required in scenarios
        assert scenarios[required]["python"]["passed"] is True
        assert scenarios[required]["python"]["failures"] == []
