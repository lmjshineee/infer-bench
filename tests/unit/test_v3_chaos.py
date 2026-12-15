"""Unit tests for the V3C red-team chaos arena."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.v3_chaos

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA_SCRIPT = REPO_ROOT / "scripts" / "v3_chaos_arena.py"
REQUIRED_SCENARIOS = (
    "split_utf8_and_sticky",
    "rate_limit_429_storm",
    "mid_stream_disconnect_and_malformed",
    "warmup_and_headers",
)

_FAKE_ENGINE_SOURCE = """#!/usr/bin/env python3
import json
import sys

arguments = sys.argv[1:]
output = arguments[arguments.index("--out") + 1]
report = {
    "scenario": "fake-invariant-violation",
    "target_url": "http://127.0.0.1:1",
    "total_requests": 1,
    "completed_requests": 1,
    "failed_requests": 0,
    "error_rate": 0.0,
    "duration_s": 1.0,
    "rps": 1.0,
    "output_tokens_per_sec": 0.0,
    "ttft_ms": {
        "count": 0,
        "mean": 0.0,
        "p50": 0.0,
        "p95": 0.0,
        "p99": 0.0,
        "min": 0.0,
        "max": 0.0,
    },
    "itl_ms": None,
    "e2e_ms": None,
    "errors": {"invalid_json": 1},
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(report, handle)
"""


async def _run_arena(*args: str, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(ARENA_SCRIPT),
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


@pytest.mark.parametrize("engine_arg", ["gpu", "python,gpu", ""])
async def test_invalid_engines_return_exit_1(tmp_path: Path, engine_arg: str) -> None:
    json_out = tmp_path / "chaos.json"
    code, _stdout, stderr = await _run_arena("--engines", engine_arg, "--json-out", str(json_out))
    assert code == 1
    assert "error:" in stderr
    assert not json_out.exists()


async def test_unavailable_engine_returns_exit_1(tmp_path: Path) -> None:
    env = {**os.environ, "INFER_BENCH_RUST_BIN": str(tmp_path / "missing-engine")}
    code, _stdout, stderr = await _run_arena("--engines", "rust", env=env)
    assert code == 1
    assert "engine 'rust' is unavailable" in stderr


async def test_python_engine_passes_all_chaos_scenarios(tmp_path: Path) -> None:
    json_out = tmp_path / "chaos.json"
    code, stdout, stderr = await _run_arena("--engines", "python", "--json-out", str(json_out))
    assert code == 0, f"stdout={stdout}\nstderr={stderr}"
    assert stderr == ""

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["engines"] == ["python"]
    assert list(payload["scenarios"]) == list(REQUIRED_SCENARIOS)
    for scenario in REQUIRED_SCENARIOS:
        assert payload["scenarios"][scenario]["python"] == {
            "passed": True,
            "failures": [],
        }
        assert scenario in stdout
    assert "Overall: PASS" in stdout


async def test_engine_invariant_violation_returns_exit_2_and_failure_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_engine = tmp_path / "fake-infer-bench-rs"
    fake_engine.write_text(_FAKE_ENGINE_SOURCE, encoding="utf-8")
    fake_engine.chmod(0o755)
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(fake_engine))

    json_out = tmp_path / "chaos-fail.json"
    code, stdout, stderr = await _run_arena("--engines", "python,rust", "--json-out", str(json_out))
    assert code == 2, f"stdout={stdout}\nstderr={stderr}"
    assert stderr == ""

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["engines"] == ["python", "rust"]
    for scenario in REQUIRED_SCENARIOS:
        matrix = payload["scenarios"][scenario]
        assert matrix["python"] == {"passed": True, "failures": []}
        assert matrix["rust"]["passed"] is False
        assert matrix["rust"]["failures"]

    split_failures = payload["scenarios"]["split_utf8_and_sticky"]["rust"]["failures"]
    assert any("total_requests=1, expected 3" in failure for failure in split_failures)
    assert any("errors[invalid_json]=1, expected 0" in failure for failure in split_failures)
    assert "Overall: FAIL" in stdout
    assert "FAIL" in stdout
    assert "total_requests=1, expected 3" in stdout
