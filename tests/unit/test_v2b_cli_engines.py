"""Unit tests for V2B: unified multi-engine CLI subcommands and options."""

from __future__ import annotations

import json
import shlex
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from infer_bench import cli
from infer_bench.engines import BUILD_HINTS
from infer_bench.schemas import BenchmarkReport, EngineInfo, LatencyStats, MockConfig

pytestmark = pytest.mark.v2b


def _make_fake_executable(path: Path, python_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    impl_path = path.parent / f"{path.name}_impl.py"
    impl_path.write_text(textwrap.dedent(python_body).lstrip(), encoding="utf-8")
    py_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(impl_path))}"
    path.write_text(f'#!/bin/sh\nexec {py_cmd} "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_scenario(path: Path, *, name: str = "v2b-unit") -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 2",
                "max_tokens: 3",
                "timeout_s: 5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _sample_report_dict(scenario: str = "v2b-unit") -> dict[str, Any]:
    stats = LatencyStats(
        count=2,
        mean=9.0,
        p50=9.0,
        p95=11.0,
        p99=11.5,
        min=7.0,
        max=11.5,
    )
    return BenchmarkReport(
        scenario=scenario,
        target_url="http://127.0.0.1:8080",
        total_requests=2,
        completed_requests=2,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.1,
        rps=20.0,
        output_tokens_per_sec=60.0,
        ttft_ms=stats,
        itl_ms=stats,
        e2e_ms=stats,
        errors={},
    ).to_dict()


# --------------------------------------------------------------------------- parser


def test_parser_defaults_and_engine_choices() -> None:
    parser = cli.build_parser()

    engines_args = parser.parse_args(["engines"])
    assert engines_args.command == "engines"
    assert engines_args.as_json is False

    engines_json_args = parser.parse_args(["engines", "--json"])
    assert engines_json_args.as_json is True

    run_args = parser.parse_args(
        ["run", "--scenario", "s.yaml", "--target", "http://127.0.0.1:8080", "--out", "r.json"]
    )
    assert run_args.engine == "python"
    assert run_args.engine_bin is None

    mock_args = parser.parse_args(["mock"])
    assert mock_args.engine == "python"
    assert mock_args.engine_bin is None


def test_mock_rejects_cpp_engine_via_cli_main(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["mock", "--engine", "cpp"]) == 1
    captured = capsys.readouterr()
    assert "error" in captured.err
    assert "Traceback" not in captured.err


# --------------------------------------------------------------------------- engines subcommand


def test_cli_engines_text_table_and_json_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(tmp_path / "missing-rs"))
    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))

    assert cli.main(["engines"]) == 0
    table_out = capsys.readouterr().out
    assert "python" in table_out
    assert "in-process" in table_out
    assert "rust" in table_out
    assert "cpp" in table_out
    assert BUILD_HINTS["rust"] in table_out
    assert BUILD_HINTS["cpp"] in table_out

    fake_rs = _make_fake_executable(tmp_path / "fake-rs", "raise SystemExit(0)\n")
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(fake_rs))

    assert cli.main(["engines", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    items = [EngineInfo.from_dict(item) for item in payload]
    assert [item.name for item in items] == ["python", "rust", "cpp"]
    assert items[0].available is True
    assert items[1].available is True
    assert items[1].source == "env"
    assert items[2].available is False


# --------------------------------------------------------------------------- run subcommand


def test_cli_run_missing_explicit_cpp_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    out_json = tmp_path / "out.json"
    monkeypatch.setenv("INFER_BENCH_CPP_BIN", str(tmp_path / "missing-cpp"))

    code = cli.main(
        [
            "run",
            "--engine",
            "cpp",
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:1",
            "--out",
            str(out_json),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert BUILD_HINTS["cpp"] in err
    assert "Traceback" not in err
    assert not out_json.exists()


@pytest.mark.parametrize("engine_choice", ["python", "auto"])
def test_cli_run_rejects_engine_bin_with_python_or_auto(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    engine_choice: str,
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    fake_bin = _make_fake_executable(tmp_path / "fake_bin", "raise SystemExit(0)\n")

    code = cli.main(
        [
            "run",
            "--engine",
            engine_choice,
            "--engine-bin",
            str(fake_bin),
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:1",
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 1
    assert "Traceback" not in capsys.readouterr().err


def test_cli_run_external_cpp_override_creates_nested_out_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="v2b-cpp")
    payload = json.dumps(_sample_report_dict("v2b-cpp"), indent=2) + "\n"
    fake_cpp = _make_fake_executable(
        tmp_path / "fake_cpp",
        f"""
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text({payload!r}, encoding="utf-8")
        """,
    )
    out_json = tmp_path / "nested" / "sub" / "report.json"

    code = cli.main(
        [
            "run",
            "--engine",
            "cpp",
            "--engine-bin",
            str(fake_cpp),
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:8080",
            "--out",
            str(out_json),
        ]
    )
    assert code == 0
    assert out_json.is_file()
    out = capsys.readouterr().out
    assert "engine" in out
    assert "cpp" in out
    assert "ttft_ms" in out
    assert "report written to:" in out


def test_cli_run_external_failure_redacts_api_key_and_rejects_malformed_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    secret = "sk-cli-secret-888"

    fail_bin = _make_fake_executable(
        tmp_path / "fail_cpp",
        f"""
        import sys
        sys.stderr.write("unauthorized {secret}\\n")
        raise SystemExit(2)
        """,
    )
    code_fail = cli.main(
        [
            "run",
            "--engine",
            "cpp",
            "--engine-bin",
            str(fail_bin),
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:8080",
            "--out",
            str(tmp_path / "fail.json"),
            "--api-key",
            secret,
        ]
    )
    assert code_fail == 1
    err_fail = capsys.readouterr().err
    assert secret not in err_fail
    assert "***" in err_fail
    assert "Traceback" not in err_fail

    broken_bin = _make_fake_executable(
        tmp_path / "broken_cpp",
        """
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text("{broken", encoding="utf-8")
        """,
    )
    code_broken = cli.main(
        [
            "run",
            "--engine",
            "cpp",
            "--engine-bin",
            str(broken_bin),
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:8080",
            "--out",
            str(tmp_path / "broken.json"),
        ]
    )
    assert code_broken == 1
    assert "Traceback" not in capsys.readouterr().err


def test_cli_run_auto_picks_rust_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="v2b-auto")
    payload = json.dumps(_sample_report_dict("v2b-auto"), indent=2) + "\n"
    fake_rs = _make_fake_executable(
        tmp_path / "auto_rs",
        f"""
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text({payload!r}, encoding="utf-8")
        """,
    )
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(fake_rs))
    out_json = tmp_path / "auto_report.json"

    code = cli.main(
        [
            "run",
            "--engine",
            "auto",
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:8080",
            "--out",
            str(out_json),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "engine" in out
    assert "rust" in out


# --------------------------------------------------------------------------- mock subcommand


def test_cli_mock_rust_missing_and_override_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(tmp_path / "missing-rs"))
    assert cli.main(["mock", "--engine", "rust"]) == 1
    err = capsys.readouterr().err
    assert BUILD_HINTS["rust"] in err
    assert "Traceback" not in err

    ok_rs = _make_fake_executable(tmp_path / "mock_ok", "raise SystemExit(0)\n")
    assert cli.main(["mock", "--engine", "rust", "--engine-bin", str(ok_rs)]) == 0

    fail_rs = _make_fake_executable(tmp_path / "mock_fail", "raise SystemExit(3)\n")
    assert cli.main(["mock", "--engine", "rust", "--engine-bin", str(fail_rs)]) == 1
    assert "exited with code 1" in capsys.readouterr().err

    assert cli.main(["mock", "--engine", "auto", "--engine-bin", str(ok_rs)]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_cli_mock_auto_with_fault_injection_routes_to_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rs = _make_fake_executable(tmp_path / "fake_rs", "raise SystemExit(99)\n")
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(fake_rs))

    seen: list[MockConfig] = []

    async def _fake_serve(config: MockConfig) -> None:
        seen.append(config)

    monkeypatch.setattr(cli, "_serve_mock", _fake_serve)
    assert cli.main(["mock", "--engine", "auto", "--fail-rate", "0.5"]) == 0
    assert len(seen) == 1
    assert seen[0].fail_rate == 0.5
