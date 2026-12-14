"""Locked v1 high-concurrency blind-race benchmark arena.

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from infer_bench.mock_server import MockSSEServer
from infer_bench.scenario import load_scenario
from infer_bench.schemas import BenchmarkReport, MockConfig

_RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\b", re.MULTILINE)


def _parse_peak_rss_mb(stderr_text: str) -> float | None:
    match = _RSS_RE.search(stderr_text)
    if match is None:
        return None
    return int(match.group(1)) / (1024.0 * 1024.0)


async def _run_one_round(
    engine_cmd: list[str],
    scenario_path: Path,
    expected_requests: int,
    target_url: str,
    out_path: Path,
) -> dict[str, Any]:
    cmd = [
        *engine_cmd,
        "run",
        "--scenario",
        str(scenario_path),
        "--target",
        target_url,
        "--out",
        str(out_path),
    ]
    use_mac_time = os.uname().sysname == "Darwin" and Path("/usr/bin/time").exists()
    exec_cmd = ["/usr/bin/time", "-l", *cmd] if use_mac_time else cmd

    t0 = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        *exec_cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    wall_s = time.perf_counter() - t0
    stderr_text = stderr_b.decode("utf-8", errors="replace")
    stdout_text = stdout_b.decode("utf-8", errors="replace")

    if proc.returncode != 0:
        raise RuntimeError(
            f"engine exited with {proc.returncode}\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{stdout_text}\nstderr:\n{stderr_text}"
        )
    if not out_path.exists():
        raise RuntimeError(f"engine did not produce report JSON at {out_path}")

    report = BenchmarkReport.from_dict(json.loads(out_path.read_text(encoding="utf-8")))
    if report.completed_requests != expected_requests or report.failed_requests != 0:
        raise RuntimeError(
            f"integrity failure: completed={report.completed_requests}/{expected_requests}, "
            f"failed={report.failed_requests}, errors={report.errors}"
        )
    if report.ttft_ms is None or report.itl_ms is None:
        raise RuntimeError("integrity failure: ttft_ms or itl_ms is None")

    return {
        "wall_s": wall_s,
        "ttft_p50_ms": report.ttft_ms.p50,
        "ttft_p95_ms": report.ttft_ms.p95,
        "ttft_p99_ms": report.ttft_ms.p99,
        "itl_p95_ms": report.itl_ms.p95,
        "tok_s": report.output_tokens_per_sec,
        "rps": report.rps,
        "peak_rss_mb": _parse_peak_rss_mb(stderr_text) if use_mac_time else None,
    }


async def _run_arena(
    label: str,
    scenario_path: Path,
    rounds: int,
    engine_cmd: list[str],
    *,
    ttft_ms: float = 5.0,
    itl_ms: float = 1.0,
    target_url: str | None = None,
) -> dict[str, Any]:
    scenario = load_scenario(scenario_path)
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="infer-bench-arena-") as tmp_dir:
        if target_url is not None:
            for idx in range(rounds):
                out_path = Path(tmp_dir) / f"round_{idx}.json"
                res = await _run_one_round(
                    engine_cmd=engine_cmd,
                    scenario_path=scenario_path,
                    expected_requests=scenario.num_requests,
                    target_url=target_url,
                    out_path=out_path,
                )
                results.append(res)
        else:
            mock_cfg = MockConfig(
                ttft_ms=ttft_ms,
                itl_ms=itl_ms,
                default_output_tokens=scenario.max_tokens,
                prefix_cache_ttft_factor=1.0,
            )
            async with MockSSEServer(mock_cfg) as server:
                for idx in range(rounds):
                    out_path = Path(tmp_dir) / f"round_{idx}.json"
                    res = await _run_one_round(
                        engine_cmd=engine_cmd,
                        scenario_path=scenario_path,
                        expected_requests=scenario.num_requests,
                        target_url=server.base_url,
                        out_path=out_path,
                    )
                    results.append(res)

    measured = results[1:] if rounds >= 2 else results
    rss_values = [r["peak_rss_mb"] for r in measured if r["peak_rss_mb"] is not None]
    summary = {
        "label": label,
        "rounds_measured": len(measured),
        "wall_s": round(statistics.median(r["wall_s"] for r in measured), 4),
        "ttft_p50_ms": round(statistics.median(r["ttft_p50_ms"] for r in measured), 2),
        "ttft_p95_ms": round(statistics.median(r["ttft_p95_ms"] for r in measured), 2),
        "ttft_p99_ms": round(statistics.median(r["ttft_p99_ms"] for r in measured), 2),
        "itl_p95_ms": round(statistics.median(r["itl_p95_ms"] for r in measured), 2),
        "tok_s": round(statistics.median(r["tok_s"] for r in measured), 2),
        "rps": round(statistics.median(r["rps"] for r in measured), 2),
        "peak_rss_mb": round(statistics.median(rss_values), 2) if rss_values else None,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run high-concurrency benchmark arena against local MockSSEServer."
    )
    parser.add_argument("--label", required=True, help="competitor label")
    parser.add_argument("--rounds", type=int, default=2, help="total rounds (>=2 skips warmup)")
    parser.add_argument(
        "--scenario",
        type=Path,
        default=Path("scenarios/v1_high_conc.yaml"),
        help="scenario YAML path",
    )
    parser.add_argument("--ttft-ms", type=float, default=5.0, help="mock TTFT in ms")
    parser.add_argument("--itl-ms", type=float, default=1.0, help="mock ITL in ms")
    parser.add_argument(
        "--target-url",
        default=None,
        help="external target server base URL (skips in-process Python MockSSEServer)",
    )
    parser.add_argument("engine_cmd", nargs=argparse.REMAINDER, help="engine command prefix")
    args = parser.parse_args(argv)

    cmd = list(args.engine_cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing engine command after '--'")
    if args.rounds <= 0:
        parser.error("--rounds must be >= 1")

    summary = asyncio.run(
        _run_arena(
            args.label,
            args.scenario,
            args.rounds,
            cmd,
            ttft_ms=args.ttft_ms,
            itl_ms=args.itl_ms,
            target_url=args.target_url,
        )
    )
    rss_str = f"{summary['peak_rss_mb']:.1f}MB" if summary["peak_rss_mb"] is not None else "N/A"
    print(
        f"[ARENA] {summary['label']}: wall={summary['wall_s']:.3f}s | "
        f"TTFT p50/p95/p99={summary['ttft_p50_ms']:.2f}/{summary['ttft_p95_ms']:.2f}/"
        f"{summary['ttft_p99_ms']:.2f}ms | ITL p95={summary['itl_p95_ms']:.2f}ms | "
        f"tok/s={summary['tok_s']:.1f} | rps={summary['rps']:.1f} | peak_rss={rss_str}"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
