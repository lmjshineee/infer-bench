"""Unit tests for V2A: multi-engine discovery, resolution, and subprocess execution."""

from __future__ import annotations

import json
import os
import shlex
import signal
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from infer_bench.engines import (
    BUILD_HINTS,
    ENV_BIN_VARS,
    EngineExecutionError,
    EngineUnavailableError,
    build_mock_command,
    build_run_command,
    discover_engine,
    discover_engines,
    resolve_engine,
    run_with_engine,
    serve_mock_subprocess,
)
from infer_bench.schemas import BenchmarkReport, EngineInfo, LatencyStats, MockConfig

pytestmark = pytest.mark.v2a


def _make_fake_executable(path: Path, python_body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    impl_path = path.parent / f"{path.name}_impl.py"
    impl_path.write_text(textwrap.dedent(python_body).lstrip(), encoding="utf-8")
    py_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(impl_path))}"
    path.write_text(f'#!/bin/sh\nexec {py_cmd} "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_scenario(path: Path, *, content: str | None = None) -> Path:
    if content is None:
        content = "\n".join(
            [
                "name: v2a-unit",
                "model: mock-llm",
                "num_requests: 2",
                "max_concurrency: 2",
                "max_tokens: 3",
                "timeout_s: 5.0",
            ]
        )
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    return path


def _valid_report_dict() -> dict[str, Any]:
    stats = LatencyStats(
        count=2,
        mean=10.0,
        p50=10.0,
        p95=12.0,
        p99=12.5,
        min=8.0,
        max=12.5,
    )
    return BenchmarkReport(
        scenario="v2a-unit",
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


# --------------------------------------------------------------------------- discovery


def test_discover_rejects_executable_directory_and_non_executable_file(tmp_path: Path) -> None:
    exec_dir = tmp_path / "exec_dir"
    exec_dir.mkdir(mode=0o755)
    non_exec = tmp_path / "non_exec"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)

    for bad_path in (exec_dir, non_exec):
        info = discover_engine("cpp", env={"PATH": ""}, repo_root=tmp_path, engine_bin=bad_path)
        assert info.available is False
        assert info.executable is None
        assert info.source == "override"
        assert info.build_hint == BUILD_HINTS["cpp"]


def test_discover_treats_blank_env_as_unset_and_fails_closed_on_invalid_env(
    tmp_path: Path,
) -> None:
    ws_cpp = _make_fake_executable(
        tmp_path / "engines" / "cpp" / "build" / "infer-bench-cpp",
        "raise SystemExit(0)\n",
    )

    blank_env_info = discover_engine(
        "cpp",
        env={"PATH": "", ENV_BIN_VARS["cpp"]: "   "},
        repo_root=tmp_path,
    )
    assert blank_env_info.available is True
    assert blank_env_info.executable == str(ws_cpp.resolve())
    assert blank_env_info.source == "workspace"

    invalid_env_info = discover_engine(
        "cpp",
        env={"PATH": "", ENV_BIN_VARS["cpp"]: str(tmp_path / "missing-cpp")},
        repo_root=tmp_path,
    )
    assert invalid_env_info.available is False
    assert invalid_env_info.executable is None
    assert invalid_env_info.source == "env"


def test_discover_explicit_empty_env_does_not_leak_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_bin_dir = tmp_path / "host_bin"
    _make_fake_executable(host_bin_dir / "infer-bench-cpp", "raise SystemExit(0)\n")
    monkeypatch.setenv("PATH", str(host_bin_dir))

    isolated = discover_engine("cpp", env={}, repo_root=tmp_path)
    assert isolated.available is False
    assert isolated.executable is None
    assert isolated.source is None

    with_path = discover_engine("cpp", env={"PATH": str(host_bin_dir)}, repo_root=tmp_path)
    assert with_path.available is True
    assert with_path.source == "path"


def test_discover_engines_rust_release_beats_debug_and_cpp_modes(tmp_path: Path) -> None:
    debug_rs = _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "debug" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    cpp_bin = _make_fake_executable(
        tmp_path / "engines" / "cpp" / "build" / "infer-bench-cpp",
        "raise SystemExit(0)\n",
    )

    first = {item.name: item for item in discover_engines(env={"PATH": ""}, repo_root=tmp_path)}
    assert first["rust"].executable == str(debug_rs.resolve())
    assert first["cpp"].executable == str(cpp_bin.resolve())
    assert first["cpp"].modes == ("run",)

    release_rs = _make_fake_executable(
        tmp_path / "engines" / "rust" / "target" / "release" / "infer-bench-rs",
        "raise SystemExit(0)\n",
    )
    second = discover_engine("rust", env={"PATH": ""}, repo_root=tmp_path)
    assert second.executable == str(release_rs.resolve())


# --------------------------------------------------------------------------- resolution


def test_resolve_engine_validates_inputs_and_reports_informative_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported mode"):
        resolve_engine("python", mode="compare", env={"PATH": ""}, repo_root=tmp_path)
    with pytest.raises(ValueError, match="unsupported engine"):
        resolve_engine("cpp", mode="mock", env={"PATH": ""}, repo_root=tmp_path)
    with pytest.raises(ValueError, match="--engine-bin"):
        resolve_engine("auto", mode="run", env={"PATH": ""}, repo_root=tmp_path, engine_bin="x")
    with pytest.raises(ValueError, match="--engine-bin"):
        resolve_engine("python", mode="mock", env={"PATH": ""}, repo_root=tmp_path, engine_bin="x")

    missing_override = tmp_path / "nope-cpp"
    with pytest.raises(EngineUnavailableError) as exc_override:
        resolve_engine(
            "cpp",
            mode="run",
            env={"PATH": ""},
            repo_root=tmp_path,
            engine_bin=missing_override,
        )
    assert str(missing_override) in str(exc_override.value)
    assert BUILD_HINTS["cpp"] in str(exc_override.value)

    missing_env = tmp_path / "nope-env-rs"
    with pytest.raises(EngineUnavailableError) as exc_env:
        resolve_engine(
            "rust",
            mode="run",
            env={"PATH": "", ENV_BIN_VARS["rust"]: str(missing_env)},
            repo_root=tmp_path,
        )
    assert ENV_BIN_VARS["rust"] in str(exc_env.value)
    assert BUILD_HINTS["rust"] in str(exc_env.value)


# --------------------------------------------------------------------------- commands & execution


def test_build_run_command_and_mock_command_validations(tmp_path: Path) -> None:
    py_info = discover_engine("python", env={"PATH": ""}, repo_root=tmp_path)
    with pytest.raises(ValueError):
        build_run_command(
            py_info,
            scenario_path="s.yaml",
            target_url="http://127.0.0.1:8080",
            out_path="o.json",
        )

    unavailable_rs = discover_engine("rust", env={"PATH": ""}, repo_root=tmp_path)
    with pytest.raises(EngineUnavailableError):
        build_run_command(
            unavailable_rs,
            scenario_path="s.yaml",
            target_url="http://127.0.0.1:8080",
            out_path="o.json",
        )
    with pytest.raises(EngineUnavailableError):
        build_mock_command(unavailable_rs, MockConfig())
    with pytest.raises(EngineUnavailableError):
        build_mock_command(py_info, MockConfig())

    avail_rs = EngineInfo(
        name="rust",
        available=True,
        executable="/tmp/fake-rs",
        modes=("run", "mock"),
        source="override",
    )
    cmd = build_run_command(
        avail_rs,
        scenario_path="s.yaml",
        target_url="http://127.0.0.1:8080",
        out_path="o.json",
        api_key="sk-123",
    )
    assert cmd == [
        "/tmp/fake-rs",
        "run",
        "--scenario",
        "s.yaml",
        "--target",
        "http://127.0.0.1:8080",
        "--out",
        "o.json",
        "--api-key",
        "sk-123",
    ]


def test_run_with_engine_validates_scenario_before_spawning_external_binary(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "spawned.marker"
    fake_bin = _make_fake_executable(
        tmp_path / "marker_engine",
        f"""
        import pathlib
        pathlib.Path({str(marker)!r}).write_text("ran", encoding="utf-8")
        """,
    )
    info = EngineInfo(
        name="rust", available=True, executable=str(fake_bin), modes=("run", "mock")
    )

    with pytest.raises(FileNotFoundError):
        run_with_engine(
            info,
            scenario_path=tmp_path / "missing.yaml",
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "out.json",
        )
    assert not marker.exists()

    bad_scenario = _write_scenario(tmp_path / "bad.yaml", content="name: bad\nnum_requests: 0\n")
    with pytest.raises(ValueError, match="num_requests"):
        run_with_engine(
            info,
            scenario_path=bad_scenario,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "out.json",
        )
    assert not marker.exists()


def test_run_with_engine_error_handling_and_secret_redaction(tmp_path: Path) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    secret = "sk-top-secret-xyz"

    # Non-zero exit with secret in stdout (stderr empty) still redacts secret.
    stdout_fail_bin = _make_fake_executable(
        tmp_path / "stdout_fail",
        f"""
        print("token rejected: {secret}")
        raise SystemExit(2)
        """,
    )
    with pytest.raises(EngineExecutionError) as exc_fail:
        run_with_engine(
            EngineInfo(name="cpp", available=True, executable=str(stdout_fail_bin)),
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "out.json",
            api_key=secret,
        )
    assert secret not in str(exc_fail.value)
    assert "***" in str(exc_fail.value)

    # Exit 0 without writing report.
    no_out_bin = _make_fake_executable(tmp_path / "no_out", "raise SystemExit(0)\n")
    with pytest.raises(EngineExecutionError, match="did not write report"):
        run_with_engine(
            EngineInfo(name="cpp", available=True, executable=str(no_out_bin)),
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "absent.json",
        )

    # Invalid JSON / non-dict JSON / missing field.
    for payload, expected in (
        ("{not json", "not valid JSON"),
        ("[]", "JSON object"),
        (json.dumps({"scenario": "only-name"}), "missing or invalid field"),
    ):
        bad_json_bin = _make_fake_executable(
            tmp_path / f"bad_{abs(hash(expected))}",
            f"""
            import pathlib, sys
            args = sys.argv[1:]
            out = args[args.index("--out") + 1]
            pathlib.Path(out).write_text({payload!r}, encoding="utf-8")
            """,
        )
        with pytest.raises(EngineExecutionError, match=expected):
            run_with_engine(
                EngineInfo(name="rust", available=True, executable=str(bad_json_bin)),
                scenario_path=scenario_path,
                target_url="http://127.0.0.1:8080",
                out_path=tmp_path / "bad.json",
            )

    # Missing executable path at launch -> EngineExecutionError (not raw FileNotFoundError).
    with pytest.raises(EngineExecutionError, match="failed to launch"):
        run_with_engine(
            EngineInfo(
                name="rust", available=True, executable=str(tmp_path / "deleted-after-resolve")
            ),
            scenario_path=scenario_path,
            target_url="http://127.0.0.1:8080",
            out_path=tmp_path / "out.json",
        )


def test_run_with_engine_success_writes_and_validates_report(tmp_path: Path) -> None:
    scenario_path = _write_scenario(tmp_path / "scenario.yaml")
    payload = json.dumps(_valid_report_dict(), indent=2) + "\n"
    ok_bin = _make_fake_executable(
        tmp_path / "ok_cpp",
        f"""
        import pathlib, sys
        args = sys.argv[1:]
        out = args[args.index("--out") + 1]
        pathlib.Path(out).write_text({payload!r}, encoding="utf-8")
        """,
    )
    out_path = tmp_path / "nested" / "dir" / "report.json"
    report = run_with_engine(
        EngineInfo(name="cpp", available=True, executable=str(ok_bin)),
        scenario_path=scenario_path,
        target_url="http://127.0.0.1:8080",
        out_path=out_path,
    )
    assert report.scenario == "v2a-unit"
    assert report.completed_requests == 2
    assert out_path.is_file()


def test_serve_mock_subprocess_exit_codes_and_signal_forwarding(tmp_path: Path) -> None:
    exit_zero_bin = _make_fake_executable(tmp_path / "mock_ok", "raise SystemExit(0)\n")
    assert (
        serve_mock_subprocess(
            EngineInfo(name="rust", available=True, executable=str(exit_zero_bin), modes=("mock",)),
            MockConfig(),
        )
        == 0
    )

    exit_fail_bin = _make_fake_executable(tmp_path / "mock_fail", "raise SystemExit(2)\n")
    assert (
        serve_mock_subprocess(
            EngineInfo(name="rust", available=True, executable=str(exit_fail_bin), modes=("mock",)),
            MockConfig(),
        )
        == 1
    )

    with pytest.raises(EngineExecutionError):
        serve_mock_subprocess(
            EngineInfo(
                name="rust",
                available=True,
                executable=str(tmp_path / "missing_mock_bin"),
                modes=("mock",),
            ),
            MockConfig(),
        )

    # Worker thread: signal.signal raises ValueError, but subprocess still succeeds cleanly.
    thread_results: list[int] = []
    worker = threading.Thread(
        target=lambda: thread_results.append(
            serve_mock_subprocess(
                EngineInfo(
                    name="rust",
                    available=True,
                    executable=str(exit_zero_bin),
                    modes=("mock",),
                ),
                MockConfig(),
            )
        )
    )
    worker.start()
    worker.join(timeout=5.0)
    assert thread_results == [0]

    # Signal forwarding: child signals readiness, parent receives SIGTERM and forwards -> returns 0.
    ready_file = tmp_path / "mock.ready"
    sleep_bin = _make_fake_executable(
        tmp_path / "mock_sleep",
        f"""
        import pathlib, time
        pathlib.Path({str(ready_file)!r}).write_text("ready", encoding="utf-8")
        time.sleep(30)
        """,
    )

    def _trigger_sigterm() -> None:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGTERM)

    killer = threading.Thread(target=_trigger_sigterm, daemon=True)
    killer.start()
    code = serve_mock_subprocess(
        EngineInfo(name="rust", available=True, executable=str(sleep_bin), modes=("mock",)),
        MockConfig(),
    )
    killer.join(timeout=5.0)
    assert code == 0
