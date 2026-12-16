"""Locked adversarial acceptance tests for infer-bench v5 (`infer-bench sweep`).

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
import textwrap
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
from aiohttp import web

from infer_bench import cli
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import (
    BenchmarkReport,
    LatencyStats,
    MockConfig,
    SweepReport,
    SweepSloRules,
)
from infer_bench.sweep import evaluate_step_slo, parse_concurrencies

pytestmark = pytest.mark.v5_sweep


def _make_fake_executable(path: Path, python_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    impl_path = path.parent / f"{path.name}_impl.py"
    impl_path.write_text(textwrap.dedent(python_body).lstrip(), encoding="utf-8")
    py_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(impl_path))}"
    path.write_text(f'#!/bin/sh\nexec {py_cmd} "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_report(
    *,
    ttft_p95: float | None = 50.0,
    itl_p95: float | None = 10.0,
    e2e_p95: float | None = 120.0,
    error_rate: float = 0.0,
    tok_s: float = 100.0,
) -> BenchmarkReport:
    def _stats(p95: float | None) -> LatencyStats | None:
        if p95 is None:
            return None
        return LatencyStats(
            count=4,
            mean=p95 * 0.9,
            p50=p95 * 0.85,
            p95=p95,
            p99=p95 * 1.1,
            min=p95 * 0.5,
            max=p95 * 1.2,
        )

    return BenchmarkReport(
        scenario="sweep-unit",
        target_url="http://127.0.0.1:8080",
        total_requests=4,
        completed_requests=int(round(4 * (1.0 - error_rate))),
        failed_requests=int(round(4 * error_rate)),
        error_rate=error_rate,
        duration_s=0.4,
        rps=10.0,
        output_tokens_per_sec=tok_s,
        ttft_ms=_stats(ttft_p95),
        itl_ms=_stats(itl_p95),
        e2e_ms=_stats(e2e_p95),
        errors={},
    )


def _sse_bytes(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {encoded}\n\n".encode()


class _ConcurrencyKneeServer:
    """Stub SSE server whose TTFT degrades sharply once in-flight concurrency >= 3."""

    def __init__(self) -> None:
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self._in_flight = 0
        self._app = web.Application()
        self._app.router.add_post("/v1/chat/completions", self._handle)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._port: int | None = None

    @property
    def base_url(self) -> str:
        assert self._port is not None
        return f"http://127.0.0.1:{self._port}"

    async def __aenter__(self) -> _ConcurrencyKneeServer:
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
        headers = {k.lower(): v for k, v in request.headers.items()}
        body = json.loads(await request.read())
        self.requests.append((headers, body))

        self._in_flight += 1
        try:
            # Give concurrent waves a brief moment to overlap, then apply knee penalty.
            await asyncio.sleep(0.008)
            if self._in_flight >= 3:
                await asyncio.sleep(0.095)
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            for idx in range(3):
                if idx > 0:
                    await asyncio.sleep(0.002)
                await resp.write(
                    _sse_bytes(
                        {
                            "id": f"k-{idx}",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": f" tok{idx}"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        finally:
            self._in_flight -= 1


async def _run_cli_subprocess(
    *args: str, env: dict[str, str] | None = None
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "infer_bench.cli",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    stdout_b, stderr_b = await proc.communicate()
    assert proc.returncode is not None
    return (
        proc.returncode,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


def test_parse_concurrencies_sorts_and_rejects_invalid() -> None:
    assert parse_concurrencies("8, 2, 4") == [2, 4, 8]
    assert parse_concurrencies("1") == [1]
    for bad in ("", "0", "-2", "1,1", "1,abc", "1,2.5", "1,", ",2"):
        with pytest.raises(ValueError):
            parse_concurrencies(bad)


def test_evaluate_step_slo_checks_all_bounds_and_fails_closed_on_none() -> None:
    rules = SweepSloRules(
        max_ttft_p95_ms=50.0,
        max_itl_p95_ms=10.0,
        max_e2e_p95_ms=120.0,
        max_error_rate=0.05,
    )
    # Inclusive boundaries pass.
    assert evaluate_step_slo(_make_report(error_rate=0.05), rules) == []

    # Multiple violations all reported.
    failures = evaluate_step_slo(
        _make_report(ttft_p95=80.0, itl_p95=20.0, e2e_p95=200.0, error_rate=0.2), rules
    )
    assert len(failures) == 4

    # Missing latency bucket fails closed when threshold is configured.
    none_failures = evaluate_step_slo(_make_report(ttft_p95=None), rules)
    assert none_failures


async def test_cli_sweep_finds_capacity_knee_and_preserves_v3_fields(tmp_path: Path) -> None:
    scenario_content = "\n".join(
        [
            "name: v5-knee",
            "model: mock-llm",
            "num_requests: 4",
            "max_concurrency: 1",
            "max_tokens: 3",
            "timeout_s: 5.0",
            "warmup_requests: 1",
            "include_usage: true",
            "extra_headers:",
            "  X-Tenant-Id: sweep-v5",
        ]
    )
    scenario_path = tmp_path / "knee.yaml"
    scenario_path.write_text(scenario_content + "\n", encoding="utf-8")
    out_dir = tmp_path / "out_knee"

    async with _ConcurrencyKneeServer() as server:
        code, stdout, stderr = await _run_cli_subprocess(
            "sweep",
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--concurrencies",
            "4,1",
            "--out-dir",
            str(out_dir),
            "--max-ttft-p95-ms",
            "50.0",
            "--max-error-rate",
            "0.01",
        )
        assert code == 0, f"stdout={stdout}\nstderr={stderr}"
        assert len(server.requests) == 10  # 2 steps x (1 warmup + 4 measured)
        for headers, body in server.requests:
            assert headers.get("x-tenant-id") == "sweep-v5"
            assert body.get("stream_options") == {"include_usage": True}

    # Original scenario YAML must never be mutated.
    assert scenario_path.read_text(encoding="utf-8") == scenario_content + "\n"

    summary_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"
    assert summary_path.is_file()
    assert md_path.is_file()
    assert (out_dir / "steps" / "c1.json").is_file()
    assert (out_dir / "steps" / "c4.json").is_file()

    report = SweepReport.from_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    assert report.scenario == "v5-knee"
    assert report.engine == "python"
    assert report.concurrencies == [1, 4]
    assert report.stopped_early is False
    assert report.max_safe_concurrency == 1
    assert report.peak_safe_tok_s > 0.0
    assert len(report.steps) == 2
    assert report.steps[0].concurrency == 1 and report.steps[0].passed is True
    assert report.steps[1].concurrency == 4 and report.steps[1].passed is False
    assert report.steps[1].failures

    md = md_path.read_text(encoding="utf-8")
    assert "v5-knee" in md
    assert "PASS" in md and "FAIL" in md


async def test_cli_sweep_stop_on_violation_and_exit_2_when_no_safe_concurrency(
    tmp_path: Path,
) -> None:
    scenario_path = tmp_path / "tight.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                "name: v5-stop-early",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 1",
                "max_tokens: 2",
                "timeout_s: 5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_stop"

    mock_cfg = MockConfig(ttft_ms=25.0, itl_ms=2.0, default_output_tokens=2)
    async with MockSSEServer(mock_cfg) as server:
        code, stdout, stderr = await _run_cli_subprocess(
            "sweep",
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--concurrencies",
            "1,2,4",
            "--out-dir",
            str(out_dir),
            "--max-ttft-p95-ms",
            "1.0",
            "--stop-on-violation",
        )
        assert code == 2, f"stdout={stdout}\nstderr={stderr}"

    report = SweepReport.from_dict(
        json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    )
    assert report.stopped_early is True
    assert report.max_safe_concurrency is None
    assert report.peak_safe_tok_s == 0.0
    assert [step.concurrency for step in report.steps] == [1]
    assert report.steps[0].passed is False
    assert not (out_dir / "steps" / "c2.json").exists()


async def test_cli_sweep_config_errors_and_api_key_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = tmp_path / "s.yaml"
    scenario_path.write_text(
        "name: s\nnum_requests: 2\nmax_concurrency: 1\nmax_tokens: 2\ntimeout_s: 5.0\n",
        encoding="utf-8",
    )

    for bad_args in (
        ["--scenario", str(tmp_path / "absent.yaml"), "--concurrencies", "1,2"],
        ["--scenario", str(scenario_path), "--concurrencies", "0,2"],
        ["--scenario", str(scenario_path), "--concurrencies", "2,2"],
        ["--scenario", str(scenario_path), "--concurrencies", "1", "--max-ttft-p95-ms", "-5"],
        ["--scenario", str(scenario_path), "--concurrencies", "1", "--max-error-rate", "-0.1"],
    ):
        code = cli.main(
            [
                "sweep",
                *bad_args,
                "--target",
                "http://127.0.0.1:1",
                "--out-dir",
                str(tmp_path / "bad_out"),
            ]
        )
        assert code == 1
        assert "Traceback" not in capsys.readouterr().err

    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))
    assert (
        cli.main(
            [
                "sweep",
                "--scenario",
                str(scenario_path),
                "--target",
                "http://127.0.0.1:1",
                "--concurrencies",
                "1,2",
                "--engine",
                "cpp",
                "--out-dir",
                str(tmp_path / "missing_cpp_out"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "make -C engines/cpp" in err
    assert "Traceback" not in err

    # Secret redaction on failing external engine.
    secret = "sk-v5-sweep-secret-777"
    fail_rs = _make_fake_executable(
        tmp_path / "fail_rs",
        f"""
        import sys
        sys.stderr.write("rejected token {secret}\\n")
        raise SystemExit(1)
        """,
    )
    out_redact = tmp_path / "out_redact"
    env = {**os.environ, "INFER_BENCH_RUST_BIN": str(fail_rs)}
    code, stdout, stderr = await _run_cli_subprocess(
        "sweep",
        "--scenario",
        str(scenario_path),
        "--target",
        "http://127.0.0.1:1",
        "--concurrencies",
        "1",
        "--engine",
        "rust",
        "--api-key",
        secret,
        "--out-dir",
        str(out_redact),
        env=env,
    )
    assert code == 2, f"stdout={stdout}\nstderr={stderr}"
    summary_text = (out_redact / "summary.json").read_text(encoding="utf-8")
    md_text = (out_redact / "report.md").read_text(encoding="utf-8")
    for blob in (stdout, stderr, summary_text, md_text):
        assert secret not in blob
