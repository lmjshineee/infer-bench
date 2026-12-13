"""Locked adversarial acceptance tests for infer-bench v0.

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from infer_bench import cli
from infer_bench.mock_server import MockSSEServer
from infer_bench.runner import run_benchmark
from infer_bench.scenario import generate_prompts, load_scenario
from infer_bench.schemas import BenchmarkReport, LatencyStats, MockConfig, ScenarioConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _read_sse_stream(
    session: aiohttp.ClientSession,
    url: str,
    prompt: str,
    max_tokens: int,
) -> tuple[float, list[float], float, list[str], bool]:
    t0 = time.perf_counter()
    first_token_t: float | None = None
    token_times: list[float] = []
    tokens: list[str] = []
    saw_done = False

    payload: dict[str, Any] = {
        "model": "mock-llm",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
    }
    async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
        assert resp.status == 200
        buffer = ""
        async for raw_chunk in resp.content.iter_any():
            buffer += raw_chunk.decode("utf-8")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    continue
                obj = json.loads(data_str)
                delta = obj["choices"][0]["delta"]
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    token_times.append(now)
                    tokens.append(content)

    end_t = time.perf_counter()
    ttft_ms = ((first_token_t or end_t) - t0) * 1000.0
    e2e_ms = (end_t - t0) * 1000.0
    return ttft_ms, token_times, e2e_ms, tokens, saw_done


@pytest.mark.t01
async def test_mock_server_streams_openai_sse_and_timing() -> None:
    cfg = MockConfig(ttft_ms=80.0, itl_ms=20.0, default_output_tokens=4)
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            ttft_ms, _, e2e_ms, tokens, saw_done = await _read_sse_stream(
                session, server.base_url, "hello world", max_tokens=4
            )
        assert saw_done is True
        assert len(tokens) == 4
        assert ttft_ms >= 55.0
        assert e2e_ms >= 110.0


@pytest.mark.t01
async def test_mock_server_prefix_cache_speedup() -> None:
    cfg = MockConfig(
        ttft_ms=120.0,
        itl_ms=5.0,
        default_output_tokens=2,
        prefix_cache_ttft_factor=0.2,
        prefix_len=64,
    )
    shared = "system-prefix-block-" * 5  # 100 chars >= 64
    async with MockSSEServer(cfg) as server:
        async with aiohttp.ClientSession() as session:
            ttft1, _, _, _, done1 = await _read_sse_stream(
                session, server.base_url, shared + "req-one", max_tokens=2
            )
            ttft2, _, _, _, done2 = await _read_sse_stream(
                session, server.base_url, shared + "req-two", max_tokens=2
            )
        assert done1 is True and done2 is True
        assert ttft2 < ttft1 * 0.65
        assert server.stats["prefix_cache_hits"] >= 1


@pytest.mark.t01
async def test_mock_server_disconnect_injection() -> None:
    cfg = MockConfig(
        ttft_ms=10.0,
        itl_ms=5.0,
        default_output_tokens=6,
        disconnect_after_tokens=2,
    )
    async with MockSSEServer(cfg) as server:
        saw_done = False
        tokens: list[str] = []
        async with aiohttp.ClientSession() as session:
            try:
                _, _, _, tokens, saw_done = await _read_sse_stream(
                    session, server.base_url, "disconnect test", max_tokens=6
                )
            except aiohttp.ClientError:
                pass
        assert saw_done is False
        assert len(tokens) <= 2
        assert server.stats["injected_disconnects"] >= 1


@pytest.mark.t02
def test_scenario_loader_and_shared_prefix() -> None:
    scenario = load_scenario(REPO_ROOT / "scenarios" / "smoke_mock.yaml")
    assert scenario.name == "smoke-mock"
    assert scenario.num_requests == 12
    assert scenario.max_concurrency == 4
    assert scenario.shared_prefix_ratio == 0.5

    prompts_a = generate_prompts(scenario)
    prompts_b = generate_prompts(scenario)
    assert prompts_a == prompts_b
    assert len(prompts_a) == 12

    prefix_counts = Counter(p[:64] for p in prompts_a)
    most_common_count = prefix_counts.most_common(1)[0][1]
    assert most_common_count >= 6


@pytest.mark.t02
async def test_runner_measures_ttft_itl_against_mock() -> None:
    mock_cfg = MockConfig(
        ttft_ms=80.0,
        itl_ms=20.0,
        default_output_tokens=5,
        prefix_cache_ttft_factor=1.0,
    )
    scenario = ScenarioConfig(
        name="t02-ok",
        num_requests=6,
        max_concurrency=3,
        max_tokens=5,
        timeout_s=5.0,
    )
    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.total_requests == 6
    assert report.completed_requests == 6
    assert report.failed_requests == 0
    assert report.error_rate == 0.0
    assert report.ttft_ms is not None
    assert 55.0 <= report.ttft_ms.p50 <= 160.0
    assert report.itl_ms is not None
    assert 10.0 <= report.itl_ms.p50 <= 60.0
    assert report.e2e_ms is not None
    assert report.output_tokens_per_sec > 0.0


@pytest.mark.t02
async def test_runner_counts_disconnects_as_errors_without_polluting_latency() -> None:
    mock_cfg = MockConfig(
        ttft_ms=20.0,
        itl_ms=10.0,
        default_output_tokens=6,
        disconnect_after_tokens=2,
    )
    scenario = ScenarioConfig(
        name="t02-disconnect",
        num_requests=4,
        max_concurrency=2,
        max_tokens=6,
        timeout_s=5.0,
    )
    async with MockSSEServer(mock_cfg) as server:
        report = await run_benchmark(scenario, server.base_url)

    assert report.total_requests == 4
    assert report.completed_requests == 0
    assert report.failed_requests == 4
    assert report.error_rate == 1.0
    assert report.ttft_ms is None
    assert report.itl_ms is None
    assert report.e2e_ms is None
    assert sum(report.errors.values()) == 4


@pytest.mark.t03
async def test_cli_run_writes_valid_report_json(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                "name: cli-smoke",
                "model: mock-llm",
                "num_requests: 4",
                "max_concurrency: 2",
                "max_tokens: 3",
                "timeout_s: 5.0",
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"

    mock_cfg = MockConfig(ttft_ms=20.0, itl_ms=5.0, default_output_tokens=3)
    async with MockSSEServer(mock_cfg) as server:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "infer_bench.cli",
            "run",
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--out",
            str(out_json),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        assert proc.returncode == 0, f"stderr={stderr.decode()} stdout={stdout.decode()}"

    assert out_json.exists()
    parsed = BenchmarkReport.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert parsed.scenario == "cli-smoke"
    assert parsed.completed_requests == 4
    assert parsed.failed_requests == 0


@pytest.mark.t03
def test_cli_compare_passes_and_fails_on_regression(tmp_path: Path) -> None:
    def _make_report(ttft_p95: float, itl_p95: float, tok_s: float, err_rate: float) -> dict:
        report = BenchmarkReport(
            scenario="cmp",
            target_url="http://127.0.0.1:8080",
            total_requests=100,
            completed_requests=int(100 * (1.0 - err_rate)),
            failed_requests=int(100 * err_rate),
            error_rate=err_rate,
            duration_s=10.0,
            rps=10.0,
            output_tokens_per_sec=tok_s,
            ttft_ms=LatencyStats(
                count=100,
                mean=80.0,
                p50=75.0,
                p95=ttft_p95,
                p99=ttft_p95 + 10.0,
                min=50.0,
                max=150.0,
            ),
            itl_ms=LatencyStats(
                count=500, mean=20.0, p50=19.0, p95=itl_p95, p99=itl_p95 + 5.0, min=10.0, max=40.0
            ),
            e2e_ms=LatencyStats(
                count=100, mean=200.0, p50=190.0, p95=240.0, p99=260.0, min=150.0, max=300.0
            ),
        )
        return report.to_dict()

    base_p = tmp_path / "baseline.json"
    ok_p = tmp_path / "candidate_ok.json"
    bad_p = tmp_path / "candidate_bad.json"

    base_p.write_text(json.dumps(_make_report(100.0, 25.0, 200.0, 0.0)), encoding="utf-8")
    ok_p.write_text(json.dumps(_make_report(105.0, 26.0, 195.0, 0.0)), encoding="utf-8")
    bad_p.write_text(json.dumps(_make_report(140.0, 25.0, 200.0, 0.0)), encoding="utf-8")

    assert cli.main(["compare", str(base_p), str(ok_p)]) == 0
    assert cli.main(["compare", str(base_p), str(bad_p)]) == 2
