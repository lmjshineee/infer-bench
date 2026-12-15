"""Locked adversarial acceptance tests for infer-bench v2.

Workers MUST NOT modify this file.
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from infer_bench import cli
from infer_bench.engines import (
    BUILD_HINTS,
    EngineExecutionError,
    EngineUnavailableError,
    build_mock_command,
    build_run_command,
    discover_engine,
    discover_engines,
    resolve_engine,
    run_with_engine,
)
from infer_bench.mock_server import MockSSEServer
from infer_bench.schemas import BenchmarkReport, EngineInfo, LatencyStats, MockConfig

_LISTENING_URL_RE = re.compile(r"(https?://\S+)")


def _make_fake_executable(path: Path, python_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    impl_path = path.parent / f"{path.name}_impl.py"
    impl_path.write_text(textwrap.dedent(python_body).lstrip(), encoding="utf-8")
    py_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(impl_path))}"
    wrapper = f'#!/bin/sh\nexec {py_cmd} "$@"\n'
    path.write_text(wrapper, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_scenario(path: Path, *, name: str = "v2-test", num_requests: int = 3) -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: mock-llm",
                f"num_requests: {num_requests}",
                "max_concurrency: 2",
                "max_tokens: 3",
                "timeout_s: 5.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _sample_report_dict(
    scenario: str = "v2a-fake",
    target_url: str = "http://127.0.0.1:8080",
) -> dict[str, Any]:
    stats = LatencyStats(
        count=3,
        mean=12.0,
        p50=11.0,
        p95=15.0,
        p99=16.0,
        min=10.0,
        max=16.0,
    )
    return BenchmarkReport(
        scenario=scenario,
        target_url=target_url,
        total_requests=3,
        completed_requests=3,
        failed_requests=0,
        error_rate=0.0,
        duration_s=0.1,
        rps=30.0,
        output_tokens_per_sec=90.0,
        ttft_ms=stats,
        itl_ms=stats,
        e2e_ms=stats,
        errors={},
    ).to_dict()


@pytest.mark.v2a
def test_discover_engines_isolated_workspace_contract(tmp_path: Path) -> None:
    engines = discover_engines(env={"PATH": ""}, repo_root=tmp_path)
    assert [engine.name for engine in engines] == ["python", "rust", "cpp"]

    py, rs, cpp = engines
    assert py.available is True
    assert py.executable is None
    assert py.modes == ("run", "mock")
    assert py.source == "builtin"
    assert py.build_hint is None

    assert rs.available is False
    assert rs.executable is None
    assert rs.modes == ("run", "mock")
    assert rs.source is None
    assert "cargo build" in (rs.build_hint or "")

    assert cpp.available is False
    assert cpp.executable is None
    assert cpp.modes == ("run",)
    assert cpp.source is None
    assert "make -C engines/cpp" in (cpp.build_hint or "")


@pytest.mark.v2a
def test_discover_engine_precedence_and_fail_closed(tmp_path: Path) -> None:
    path_bin = _make_fake_executable(tmp_path / "bin" / "infer-bench-rs", "raise SystemExit(0)\n")
    debug_bin = _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "debug" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    release_bin = _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "release" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    env_bin = _make_fake_executable(tmp_path / "env_rs", "raise SystemExit(0)\n")
    override_bin = _make_fake_executable(tmp_path / "override_rs", "raise SystemExit(0)\n")
    not_exec = tmp_path / "not_exec"
    not_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    not_exec.chmod(0o644)

    env_with_path = {"PATH": str(path_bin.parent)}

    # override > env > workspace(release > debug) > path
    info_override = discover_engine(
        "rust",
        env={**env_with_path, "INFER_BENCH_RUST_BIN": str(env_bin)},
        repo_root=tmp_path,
        engine_bin=override_bin,
    )
    assert info_override.available is True
    assert info_override.executable == str(override_bin.resolve())
    assert info_override.source == "override"

    info_env = discover_engine(
        "rust",
        env={**env_with_path, "INFER_BENCH_RUST_BIN": str(env_bin)},
        repo_root=tmp_path,
    )
    assert info_env.available is True
    assert info_env.executable == str(env_bin.resolve())
    assert info_env.source == "env"

    info_release = discover_engine("rust", env=env_with_path, repo_root=tmp_path)
    assert info_release.available is True
    assert info_release.executable == str(release_bin.resolve())
    assert info_release.source == "workspace"

    release_bin.unlink()
    info_debug = discover_engine("rust", env=env_with_path, repo_root=tmp_path)
    assert info_debug.available is True
    assert info_debug.executable == str(debug_bin.resolve())
    assert info_debug.source == "workspace"

    debug_bin.unlink()
    info_path = discover_engine("rust", env=env_with_path, repo_root=tmp_path)
    assert info_path.available is True
    assert info_path.executable == str(path_bin.resolve())
    assert info_path.source == "path"

    # Fail-closed on invalid override / env: must NOT fall back to workspace or PATH.
    _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "release" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    bad_override = discover_engine(
        "rust",
        env={**env_with_path, "INFER_BENCH_RUST_BIN": str(env_bin)},
        repo_root=tmp_path,
        engine_bin=not_exec,
    )
    assert bad_override.available is False
    assert bad_override.executable is None
    assert bad_override.source == "override"

    bad_env = discover_engine(
        "rust",
        env={**env_with_path, "INFER_BENCH_RUST_BIN": str(tmp_path / "missing-env-rs")},
        repo_root=tmp_path,
    )
    assert bad_env.available is False
    assert bad_env.executable is None
    assert bad_env.source == "env"

    with pytest.raises(ValueError):
        discover_engine("python", engine_bin=override_bin)
    with pytest.raises(ValueError):
        discover_engine("go")


@pytest.mark.v2a
def test_resolve_engine_auto_and_explicit_rules(tmp_path: Path) -> None:
    rs_bin = _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "release" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    cpp_bin = _make_fake_executable(
        tmp_path / "engines" / "cpp" / "build" / "infer-bench-cpp",
        "raise SystemExit(0)\n",
    )
    clean_env = {"PATH": ""}

    # run auto order: rust -> cpp -> python
    assert resolve_engine("auto", mode="run", env=clean_env, repo_root=tmp_path).name == "rust"
    rs_bin.unlink()
    assert resolve_engine("auto", mode="run", env=clean_env, repo_root=tmp_path).name == "cpp"
    cpp_bin.unlink()
    assert resolve_engine("auto", mode="run", env=clean_env, repo_root=tmp_path).name == "python"

    # mock auto order: rust -> python, except fault injection forces python
    _make_fake_executable(rs_bin, "raise SystemExit(0)\n")
    assert resolve_engine("auto", mode="mock", env=clean_env, repo_root=tmp_path).name == "rust"
    assert (
        resolve_engine(
            "auto",
            mode="mock",
            env=clean_env,
            repo_root=tmp_path,
            require_fault_injection=True,
        ).name
        == "python"
    )

    # Explicit rust mock with fault injection must fail closed.
    with pytest.raises(EngineUnavailableError):
        resolve_engine(
            "rust",
            mode="mock",
            env=clean_env,
            repo_root=tmp_path,
            require_fault_injection=True,
        )

    # Explicit missing engine raises EngineUnavailableError with build hint.
    rs_bin.unlink()
    with pytest.raises(EngineUnavailableError, match=re.escape(BUILD_HINTS["rust"])):
        resolve_engine("rust", mode="run", env=clean_env, repo_root=tmp_path)

    # Unsupported modes and invalid engine_bin combinations raise ValueError.
    with pytest.raises(ValueError):
        resolve_engine("cpp", mode="mock", env=clean_env, repo_root=tmp_path)
    with pytest.raises(ValueError):
        resolve_engine(
            "auto", mode="run", env=clean_env, repo_root=tmp_path, engine_bin=tmp_path / "x"
        )
    with pytest.raises(ValueError):
        resolve_engine(
            "python", mode="run", env=clean_env, repo_root=tmp_path, engine_bin=tmp_path / "x"
        )


@pytest.mark.v2a
def test_build_commands_and_external_engine_execution(tmp_path: Path) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="v2a-fake")
    report_payload = json.dumps(_sample_report_dict("v2a-fake"), indent=2) + "\n"

    ok_bin = _make_fake_executable(
        tmp_path / "ok_engine",
        f"""
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text({report_payload!r}, encoding="utf-8")
        """,
    )
    ok_info = EngineInfo(
        name="rust",
        available=True,
        executable=str(ok_bin),
        modes=("run", "mock"),
        source="override",
    )

    cmd_no_key = build_run_command(
        ok_info,
        scenario_path=scenario_path,
        target_url="http://127.0.0.1:8080",
        out_path=tmp_path / "out.json",
        api_key=None,
    )
    assert "--api-key" not in cmd_no_key
    cmd_empty_key = build_run_command(
        ok_info,
        scenario_path=scenario_path,
        target_url="http://127.0.0.1:8080",
        out_path=tmp_path / "out.json",
        api_key="",
    )
    assert "--api-key" not in cmd_empty_key
    cmd_with_key = build_run_command(
        ok_info,
        scenario_path=scenario_path,
        target_url="http://127.0.0.1:8080",
        out_path=tmp_path / "out.json",
        api_key="sk-secret-999",
    )
    assert "--api-key" in cmd_with_key
    assert "sk-secret-999" in cmd_with_key

    mock_cmd = build_mock_command(
        ok_info,
        MockConfig(
            host="127.0.0.1",
            port=9090,
            ttft_ms=5.0,
            itl_ms=1.0,
            default_output_tokens=4,
            prefix_cache_ttft_factor=0.5,
        ),
    )
    for flag in (
        "--host",
        "--port",
        "--ttft-ms",
        "--itl-ms",
        "--output-tokens",
        "--prefix-factor",
    ):
        assert flag in mock_cmd
    with pytest.raises(EngineUnavailableError):
        build_mock_command(ok_info, MockConfig(fail_rate=0.1))
    with pytest.raises(EngineUnavailableError):
        build_mock_command(ok_info, MockConfig(disconnect_after_tokens=2))

    # (a) Valid run produces BenchmarkReport.
    out_ok = tmp_path / "nested" / "ok.json"
    report = run_with_engine(
        ok_info,
        scenario_path=scenario_path,
        target_url="http://127.0.0.1:8080",
        out_path=out_ok,
        api_key="sk-secret-999",
    )
    assert report.scenario == "v2a-fake"
    assert report.completed_requests == 3
    assert out_ok.exists()

    # (b) Failing subprocess redacts api_key in EngineExecutionError.
    fail_bin = _make_fake_executable(
        tmp_path / "fail_engine",
        """
        import sys
        sys.stderr.write("failed auth for sk-secret-999\\n")
        raise SystemExit(1)
        """,
    )
    fail_info = EngineInfo(
        name="rust", available=True, executable=str(fail_bin), modes=("run", "mock")
    )
    with pytest.raises(EngineExecutionError) as exc_info:
        run_with_engine(
            fail_info,
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "fail.json",
            api_key="sk-secret-999",
        )
    assert "sk-secret-999" not in str(exc_info.value)

    # (c) Exit 0 with malformed report JSON fails validation.
    broken_bin = _make_fake_executable(
        tmp_path / "broken_engine",
        """
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text('{"scenario": "broken"}', encoding="utf-8")
        """,
    )
    broken_info = EngineInfo(
        name="cpp", available=True, executable=str(broken_bin), modes=("run",)
    )
    with pytest.raises(EngineExecutionError):
        run_with_engine(
            broken_info,
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "broken.json",
        )


@pytest.mark.v2b
def test_cli_engines_json_contract(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["engines", "--json"]) == 0
    raw = json.loads(capsys.readouterr().out)
    assert isinstance(raw, list)
    items = [EngineInfo.from_dict(item) for item in raw]
    assert [item.name for item in items] == ["python", "rust", "cpp"]
    assert items[0].available is True


@pytest.mark.v2b
def test_cli_run_missing_explicit_engine_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    out_json = tmp_path / "out.json"
    monkeypatch.setenv("INFER_BENCH_RUST_BIN", str(tmp_path / "missing-rs"))

    code = cli.main(
        [
            "run",
            "--engine",
            "rust",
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
    assert "cargo build" in err
    assert "Traceback" not in err
    assert not out_json.exists()


@pytest.mark.v2b
def test_cli_run_engine_bin_override_and_unified_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="v2b-override")
    report_payload = json.dumps(_sample_report_dict("v2b-override"), indent=2) + "\n"
    fake_bin = _make_fake_executable(
        tmp_path / "fake_rust",
        f"""
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text({report_payload!r}, encoding="utf-8")
        """,
    )
    out_json = tmp_path / "report.json"

    code = cli.main(
        [
            "run",
            "--engine",
            "rust",
            "--engine-bin",
            str(fake_bin),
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
    assert "ttft_ms" in out
    assert "report written to:" in out
    parsed = BenchmarkReport.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert parsed.completed_requests == 3

    bad_code = cli.main(
        [
            "run",
            "--engine",
            "auto",
            "--engine-bin",
            str(fake_bin),
            "--scenario",
            str(scenario_path),
            "--target",
            "http://127.0.0.1:8080",
            "--out",
            str(tmp_path / "bad.json"),
        ]
    )
    assert bad_code == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.v2b
def test_cli_mock_rust_rejects_fault_injection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_rs = _make_fake_executable(tmp_path / "fake_rs", "raise SystemExit(99)\n")

    code_fail_rate = cli.main(
        ["mock", "--engine", "rust", "--engine-bin", str(fake_rs), "--fail-rate", "0.2"]
    )
    assert code_fail_rate == 1
    assert "Traceback" not in capsys.readouterr().err

    code_disconnect = cli.main(
        [
            "mock",
            "--engine",
            "rust",
            "--engine-bin",
            str(fake_rs),
            "--disconnect-after-tokens",
            "2",
        ]
    )
    assert code_disconnect == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.v2b
async def test_cli_run_cross_engine_end_to_end_and_compare(tmp_path: Path) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="v2b-e2e", num_requests=3)
    py_report = tmp_path / "python.json"

    mock_cfg = MockConfig(ttft_ms=10.0, itl_ms=2.0, default_output_tokens=3)
    async with MockSSEServer(mock_cfg) as server:
        py_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "infer_bench.cli",
            "run",
            "--engine",
            "python",
            "--scenario",
            str(scenario_path),
            "--target",
            server.base_url,
            "--out",
            str(py_report),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await py_proc.communicate()
        assert py_proc.returncode == 0, f"stderr={stderr.decode()} stdout={stdout.decode()}"
        parsed_py = BenchmarkReport.from_dict(json.loads(py_report.read_text(encoding="utf-8")))
        assert parsed_py.completed_requests == 3
        assert parsed_py.failed_requests == 0

        for name in ("rust", "cpp"):
            if not discover_engine(name).available:
                continue
            native_report = tmp_path / f"{name}.json"
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "infer_bench.cli",
                "run",
                "--engine",
                name,
                "--scenario",
                str(scenario_path),
                "--target",
                server.base_url,
                "--out",
                str(native_report),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            n_out, n_err = await proc.communicate()
            assert proc.returncode == 0, f"{name}: stderr={n_err.decode()} stdout={n_out.decode()}"
            parsed_native = BenchmarkReport.from_dict(
                json.loads(native_report.read_text(encoding="utf-8"))
            )
            assert parsed_native.completed_requests == 3
            assert parsed_native.failed_requests == 0
            assert cli.main(["compare", str(py_report), str(native_report)]) in (0, 2)


@pytest.mark.v2b
async def test_cli_mock_rust_subprocess_lifecycle(tmp_path: Path) -> None:
    if not discover_engine("rust").available:
        pytest.skip("infer-bench-rs binary not built")

    scenario_path = _write_scenario(
        tmp_path / "scenario.yaml", name="v2b-rust-mock", num_requests=3
    )
    out_json = tmp_path / "report.json"

    mock_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "infer_bench.cli",
        "mock",
        "--engine",
        "rust",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--ttft-ms",
        "5",
        "--itl-ms",
        "1",
        "--output-tokens",
        "3",
        "--prefix-factor",
        "1.0",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        assert mock_proc.stdout is not None
        target_url: str | None = None
        for _ in range(10):
            line_bytes = await asyncio.wait_for(mock_proc.stdout.readline(), timeout=5.0)
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace")
            if "listening on " in line:
                match = _LISTENING_URL_RE.search(line)
                if match:
                    target_url = match.group(1)
                    break
        assert target_url is not None, "mock server did not announce a listening URL"

        run_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "infer_bench.cli",
            "run",
            "--engine",
            "python",
            "--scenario",
            str(scenario_path),
            "--target",
            target_url,
            "--out",
            str(out_json),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        run_out, run_err = await run_proc.communicate()
        assert run_proc.returncode == 0, f"stderr={run_err.decode()} stdout={run_out.decode()}"
        report = BenchmarkReport.from_dict(json.loads(out_json.read_text(encoding="utf-8")))
        assert report.completed_requests == 3
        assert report.failed_requests == 0

        mock_proc.terminate()
        exit_code = await asyncio.wait_for(mock_proc.wait(), timeout=5.0)
        assert exit_code == 0
    finally:
        if mock_proc.returncode is None:
            mock_proc.kill()
            await mock_proc.wait()
