"""CLI integration tests for V8 subcommands (`parity-ladder`, `calibrate`, `report` routing)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from infer_bench import calibrator as calibrator_mod
from infer_bench import cli
from infer_bench.mock_server import MockSSEServer
from infer_bench.real_target import write_trace
from infer_bench.schemas import (
    BenchmarkReport,
    BenchmarkTrace,
    CalibrationMetricScore,
    CalibrationParamChange,
    CalibrationReport,
    DatasetSample,
    LadderManifest,
    LadderStepEntry,
    LatencyStats,
    MockConfig,
    ParityMetricDelta,
    ParityReport,
    ParityRules,
    PrefixCacheComparison,
    RequestTraceRecord,
    SimSummarySnapshot,
    TraceProvenance,
)


def _trace(concurrency: int) -> BenchmarkTrace:
    ttft_stats = LatencyStats(
        count=2,
        mean=25.0,
        p50=20.0,
        p95=30.0,
        p99=32.0,
        min=15.0,
        max=35.0,
    )
    itl_stats = LatencyStats(
        count=2,
        mean=4.5,
        p50=4.0,
        p95=5.0,
        p99=5.2,
        min=3.5,
        max=5.5,
    )
    e2e_stats = LatencyStats(
        count=2,
        mean=72.0,
        p50=64.0,
        p95=80.0,
        p99=82.0,
        min=56.0,
        max=85.0,
    )
    report = BenchmarkReport(
        scenario=f"v8-cli-c{concurrency}",
        target_url="http://127.0.0.1:8099",
        total_requests=2,
        completed_requests=2,
        failed_requests=0,
        error_rate=0.0,
        duration_s=1.0,
        rps=2.0,
        output_tokens_per_sec=100.0,
        ttft_ms=ttft_stats,
        itl_ms=itl_stats,
        e2e_ms=e2e_stats,
        errors={},
    )
    requests = [
        RequestTraceRecord(
            request_id=f"c{concurrency}-r{i}",
            arrival_offset_ms=float(i),
            ok=True,
            prompt_tokens=64,
            output_tokens=16,
            ttft_ms=20.0,
            tpot_ms=4.0,
            e2e_ms=80.0,
        )
        for i in range(2)
    ]
    return BenchmarkTrace(
        schema_version="1.0",
        scenario=f"v8-cli-c{concurrency}",
        target_url="http://127.0.0.1:8099",
        provenance=TraceProvenance(source="measured", runtime="llama-server", model="qwen-cli"),
        report=report,
        requests=requests,
    )


def _write_manifest(tmp_path: Path, concurrencies: list[int]) -> Path:
    out_dir = tmp_path / "ladder"
    steps_dir = out_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    steps: list[LadderStepEntry] = []
    for c in concurrencies:
        trace = _trace(c)
        write_trace(trace, steps_dir / f"c{c}_trace.json")
        report_path = steps_dir / f"c{c}_report.json"
        report_path.write_text(json.dumps(trace.report.to_dict()), encoding="utf-8")
        steps.append(
            LadderStepEntry(
                concurrency=c,
                trace_path=f"steps/c{c}_trace.json",
                report_path=f"steps/c{c}_report.json",
                completed_requests=2,
                failed_requests=0,
                error_rate=0.0,
                output_tokens_per_sec=trace.report.output_tokens_per_sec,
                ttft_p95_ms=30.0,
                tpot_p50_ms=4.0,
                e2e_p95_ms=80.0,
            )
        )
    manifest = LadderManifest(
        schema_version="1.0",
        scenario="v8-cli-scenario",
        target_url="http://127.0.0.1:8099",
        concurrencies=concurrencies,
        provenance=TraceProvenance(source="measured", runtime="llama-server", model="qwen-cli"),
        steps=steps,
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    return manifest_path


def _sim_snapshot(concurrency: int, tok_s: float) -> SimSummarySnapshot:
    return SimSummarySnapshot(
        strategy="continuous-batching",
        simulated=True,
        cost_model_version="measured-m5-q4-0.5b",
        total_requests=2,
        completed_requests=2,
        makespan_ms=100.0,
        rps=2.0,
        output_tokens_per_sec=tok_s,
        ttft_p50_ms=20.0,
        ttft_p95_ms=30.0,
        tpot_p50_ms=4.0,
        tpot_p95_ms=5.0,
        e2e_p95_ms=80.0,
    )


def test_cli_parity_ladder_success_and_failure_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-v8-cli-ladder"
    manifest_path = _write_manifest(tmp_path, [1, 4])

    def fake_replay(requests: list[dict[str, Any]], **kwargs: Any) -> dict[str, SimSummarySnapshot]:
        assert requests
        return {"continuous-batching": _sim_snapshot(1, 100.0)}

    monkeypatch.setattr(cli, "run_llm_server_replay", fake_replay)
    out_dir = tmp_path / "parity_out"
    html_out = tmp_path / "parity_out" / "parity.html"
    code = cli.main(
        [
            "parity-ladder",
            "--manifest",
            str(manifest_path),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--html-out",
            str(html_out),
            "--api-key",
            secret,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert (out_dir / "parity.json").is_file()
    assert (out_dir / "parity.md").is_file()
    assert html_out.is_file()
    assert secret not in captured.out
    assert secret not in (out_dir / "parity.json").read_text(encoding="utf-8")

    # Missing manifest -> exit 1 with single-line error and no traceback.
    bad_code = cli.main(
        [
            "parity-ladder",
            "--manifest",
            str(tmp_path / "missing.json"),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    bad_err = capsys.readouterr().err
    assert bad_code == 1
    assert "Traceback" not in bad_err

    # Invalid flags -> exit 1 single-line error.
    usage_code = cli.main(["parity-ladder", "--unknown-flag"])
    usage_err = capsys.readouterr().err
    assert usage_code == 1
    assert "Traceback" not in usage_err


def test_cli_calibrate_and_report_routing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-v8-cli-cal"
    manifest_path = _write_manifest(tmp_path, [1, 2, 4, 8])

    base_cost = {
        "stepOverheadMs": 1.83,
        "prefillBaseMs": 2.17,
        "prefillMsPerToken": 0.1217,
        "decodeBaseMs": 2.67,
        "decodeMsPerRequest": 0.086,
        "decodeFlopsPerRequest": 716_000_000.0,
        "decodeFlopsPerSecond": 1_000_000_000_000.0,
    }
    base_cost_path = tmp_path / "base_cost.json"
    base_cost_path.write_text(json.dumps(base_cost), encoding="utf-8")

    def fake_replay(requests: list[dict[str, Any]], **kwargs: Any) -> dict[str, SimSummarySnapshot]:
        cost = kwargs.get("cost_overrides") or {}
        tok_s = float(cost.get("decodeFlopsPerSecond", 1e12)) / 1e9 * 0.1
        return {"continuous-batching": _sim_snapshot(len(requests), tok_s)}

    monkeypatch.setattr(calibrator_mod, "run_llm_server_replay", fake_replay)

    out_dir = tmp_path / "cal_out"
    html_out = tmp_path / "cal_out" / "calibration.html"
    code = cli.main(
        [
            "calibrate",
            "--manifest",
            str(manifest_path),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(out_dir),
            "--base-profile",
            "measured-m5-q4-0.5b",
            "--base-cost",
            str(base_cost_path),
            "--calibrated-profile-id",
            "measured-m5-q4-0.5b-v2",
            "--tunable-param",
            "decodeFlopsPerSecond",
            "--max-evaluations",
            "8",
            "--max-throughput-err-pct",
            "20",
            "--max-ttft-p95-err-pct",
            "20",
            "--max-tpot-p50-err-pct",
            "20",
            "--max-e2e-p95-err-pct",
            "20",
            "--html-out",
            str(html_out),
            "--api-key",
            secret,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert (out_dir / "calibration.json").is_file()
    assert (out_dir / "calibration.md").is_file()
    assert html_out.is_file()
    assert secret not in captured.out

    # `report` routes CalibrationReport to calibration HTML renderer.
    routed_html = tmp_path / "routed.html"
    report_code = cli.main(
        [
            "report",
            "--input",
            str(out_dir / "calibration.json"),
            "--out",
            str(routed_html),
            "--title",
            "V8 Calibration",
        ]
    )
    captured_report = capsys.readouterr()
    assert report_code == 0
    assert routed_html.is_file()
    assert "V8 Calibration" in routed_html.read_text(encoding="utf-8")
    assert "dashboard written to:" in captured_report.out

    # `--trace` on calibration payload must fail closed.
    bad_trace_code = cli.main(
        [
            "report",
            "--input",
            str(out_dir / "calibration.json"),
            "--out",
            str(tmp_path / "bad.html"),
            "--trace",
            str(tmp_path / "ladder" / "steps" / "c1_trace.json"),
        ]
    )
    bad_trace_err = capsys.readouterr().err
    assert bad_trace_code == 1
    assert "Traceback" not in bad_trace_err

    # Using both --base-cost and --base-cost-json fails closed.
    bad_cost_code = cli.main(
        [
            "calibrate",
            "--manifest",
            str(manifest_path),
            "--llm-server-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "bad_cal"),
            "--base-cost",
            str(base_cost_path),
            "--base-cost-json",
            json.dumps(base_cost),
        ]
    )
    assert bad_cost_code == 1
    assert "Traceback" not in capsys.readouterr().err


def test_cli_report_routes_parity_and_calibration_deterministically() -> None:
    cal_payload = CalibrationReport(
        schema_version="1.0",
        title="cal-check",
        base_profile="measured-m5-q4-0.5b",
        calibrated_profile_id="calibrated-v8",
        measured_source="measured",
        simulated_source="llm_server",
        provenance=TraceProvenance(model="qwen"),
        fit_concurrencies=[1],
        holdout_concurrencies=[],
        objective_metrics=["output_tokens_per_sec"],
        evaluations=1,
        passed=True,
        rules=ParityRules(),
        before_score=CalibrationMetricScore(
            fit_mape_pct=10.0, holdout_mape_pct=None, max_abs_err_pct=10.0
        ),
        after_score=CalibrationMetricScore(
            fit_mape_pct=1.0, holdout_mape_pct=None, max_abs_err_pct=1.0
        ),
        base_cost={"decodeBaseMs": 1.0},
        calibrated_cost={"decodeBaseMs": 1.5},
        param_changes=[
            CalibrationParamChange(
                name="decodeBaseMs", before=1.0, after=1.5, rel_change_pct=50.0
            )
        ],
        before_parity=ParityReport(
            schema_version="1.0",
            kind="ladder",
            title="before",
            measured_source="measured",
            simulated_source="llm_server",
            cost_model_version="measured-m5-q4-0.5b",
            provenance=TraceProvenance(),
            passed=True,
            deltas=[ParityMetricDelta("output_tokens_per_sec", 1.0, 1.0, 0.0, 0.0)],
        ),
        after_parity=ParityReport(
            schema_version="1.0",
            kind="ladder",
            title="after",
            measured_source="measured",
            simulated_source="llm_server",
            cost_model_version="measured-m5-q4-0.5b+override",
            provenance=TraceProvenance(),
            passed=True,
            deltas=[ParityMetricDelta("output_tokens_per_sec", 1.0, 1.0, 0.0, 0.0)],
        ),
        ts_profile_snippet="id: 'calibrated-v8',",
    ).to_dict()
    assert cal_payload["calibrated_profile_id"] == "calibrated-v8"
    assert DatasetSample(sample_id="s", prompt="p", char_len=1, bucket="short").prompt == "p"


async def test_cli_prefix_ab_end_to_end_and_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as help_exc:
        cli.build_parser().parse_args(["--help"])
    assert help_exc.value.code == 0
    assert "prefix-ab" in capsys.readouterr().out

    with pytest.raises(SystemExit) as sub_help_exc:
        cli.build_parser().parse_args(["prefix-ab", "--help"])
    assert sub_help_exc.value.code == 0
    assert "cold_trace.json" in capsys.readouterr().out

    secret = "sk-prefix-ab-secret-999"
    scenario_path = tmp_path / "prefix_ab.yaml"
    scenario_path.write_text(
        "\n".join(
            [
                f"name: prefix-ab-{secret}",
                "model: mock-llm",
                "num_requests: 3",
                "max_concurrency: 1",
                "prompt_chars: 128",
                "shared_prefix_ratio: 1.0",
                "max_tokens: 4",
                "timeout_s: 5.0",
                "seed: 42",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mock_cfg = MockConfig(
        port=0,
        ttft_ms=10.0,
        itl_ms=2.0,
        default_output_tokens=4,
        prefix_cache_ttft_factor=0.25,
    )
    out_dir = tmp_path / "ab-out"
    json_out_dir = tmp_path / "ab-json-out"

    async with MockSSEServer(mock_cfg) as live:
        code = await asyncio.to_thread(
            cli.main,
            [
                "prefix-ab",
                "--scenario",
                str(scenario_path),
                "--target",
                live.base_url,
                "--out-dir",
                str(out_dir),
                "--api-key",
                secret,
            ],
        )
        captured = capsys.readouterr()
        assert code == 0
        assert "cold ttft p50:" in captured.out
        assert "warm ttft p50:" in captured.out
        assert "ttft p50 speedup:" in captured.out
        assert "prefix cache ab written to:" in captured.out
        assert secret not in captured.out
        assert secret not in captured.err

        for artifact in ("cold_trace.json", "warm_trace.json", "prefix_cache_ab.json"):
            artifact_path = out_dir / artifact
            assert artifact_path.is_file()
            assert secret not in artifact_path.read_text(encoding="utf-8")

        parsed = PrefixCacheComparison.from_dict(
            json.loads((out_dir / "prefix_cache_ab.json").read_text(encoding="utf-8"))
        )
        assert parsed.cold_trace_path == "cold_trace.json"
        assert parsed.warm_trace_path == "warm_trace.json"
        assert parsed.ttft_p50_speedup is not None

        json_code = await asyncio.to_thread(
            cli.main,
            [
                "prefix-ab",
                "--scenario",
                str(scenario_path),
                "--target",
                live.base_url,
                "--out-dir",
                str(json_out_dir),
                "--api-key",
                secret,
                "--json",
            ],
        )
        json_captured = capsys.readouterr()
        assert json_code == 0
        assert secret not in json_captured.out
        cli_parsed = PrefixCacheComparison.from_dict(json.loads(json_captured.out))
        assert cli_parsed.scenario == "prefix-ab-***"

    bad_bucket_code = cli.main(
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:9999",
            "--out-dir",
            str(tmp_path / "ab-bad-bucket"),
            "--dataset-bucket",
            "short",
        ]
    )
    bad_bucket_err = capsys.readouterr().err
    assert bad_bucket_code == 1
    assert "Traceback" not in bad_bucket_err
    assert len(bad_bucket_err.strip().splitlines()) == 1

    bad_flag_code = cli.main(["prefix-ab", "--unknown-flag"])
    bad_flag_err = capsys.readouterr().err
    assert bad_flag_code == 1
    assert "Traceback" not in bad_flag_err
    assert len(bad_flag_err.strip().splitlines()) == 1
