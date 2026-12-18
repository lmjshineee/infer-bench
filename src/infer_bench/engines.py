"""Multi-engine discovery and subprocess dispatcher contract (V2A)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from infer_bench._redaction import redact_text, redact_value
from infer_bench.runner import run_benchmark
from infer_bench.scenario import load_scenario
from infer_bench.schemas import BenchmarkReport, EngineInfo, MockConfig

RUN_ENGINES: tuple[str, ...] = ("python", "rust", "cpp")
RUN_ENGINE_CHOICES: tuple[str, ...] = ("python", "rust", "cpp", "auto")
MOCK_ENGINES: tuple[str, ...] = ("python", "rust")
MOCK_ENGINE_CHOICES: tuple[str, ...] = ("python", "rust", "auto")

AUTO_RUN_ORDER: tuple[str, ...] = ("rust", "cpp", "python")
AUTO_MOCK_ORDER: tuple[str, ...] = ("rust", "python")

ENV_BIN_VARS: dict[str, str] = {
    "rust": "INFER_BENCH_RUST_BIN",
    "cpp": "INFER_BENCH_CPP_BIN",
}

BUILD_HINTS: dict[str, str] = {
    "rust": "cargo build --release --manifest-path engines/rust/Cargo.toml",
    "cpp": "make -C engines/cpp",
}

_ENGINE_MODES: dict[str, tuple[str, ...]] = {
    "python": ("run", "mock"),
    "rust": ("run", "mock"),
    "cpp": ("run",),
}

_BIN_NAMES: dict[str, str] = {
    "rust": "infer-bench-rs",
    "cpp": "infer-bench-cpp",
}

_WORKSPACE_CANDIDATES: dict[str, tuple[tuple[str, ...], ...]] = {
    "rust": (
        ("engines", "rust", "target", "release", "infer-bench-rs"),
        ("engines", "rust", "target", "debug", "infer-bench-rs"),
    ),
    "cpp": (("engines", "cpp", "build", "infer-bench-cpp"),),
}


class EngineUnavailableError(RuntimeError):
    """Raised when a requested engine binary is missing or incompatible with the mode."""


class EngineExecutionError(RuntimeError):
    """Raised when an external engine subprocess fails or produces an invalid report."""


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _redact_secret(text: str, secret: str | None) -> str:
    return redact_text(text, secret)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def discover_engine(
    name: str,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    engine_bin: str | Path | None = None,
) -> EngineInfo:
    """Discover availability and executable path for one engine."""
    if name not in RUN_ENGINES:
        raise ValueError(f"unknown engine {name!r}; expected one of {RUN_ENGINES}")

    if name == "python":
        if engine_bin is not None:
            raise ValueError("--engine-bin cannot be used with engine 'python'")
        return EngineInfo(
            name="python",
            available=True,
            executable=None,
            modes=_ENGINE_MODES["python"],
            source="builtin",
            build_hint=None,
        )

    modes = _ENGINE_MODES[name]
    hint = BUILD_HINTS[name]
    environ = os.environ if env is None else env
    root = _default_repo_root() if repo_root is None else Path(repo_root)

    if engine_bin is not None:
        raw_override = str(engine_bin).strip()
        if raw_override:
            candidate = Path(raw_override)
            if _is_executable_file(candidate):
                return EngineInfo(
                    name=name,
                    available=True,
                    executable=str(candidate.resolve()),
                    modes=modes,
                    source="override",
                    build_hint=None,
                )
        return EngineInfo(
            name=name,
            available=False,
            executable=None,
            modes=modes,
            source="override",
            build_hint=hint,
        )

    env_var = ENV_BIN_VARS[name]
    env_val = environ.get(env_var)
    if env_val is not None and env_val.strip() != "":
        candidate = Path(env_val.strip())
        if _is_executable_file(candidate):
            return EngineInfo(
                name=name,
                available=True,
                executable=str(candidate.resolve()),
                modes=modes,
                source="env",
                build_hint=None,
            )
        return EngineInfo(
            name=name,
            available=False,
            executable=None,
            modes=modes,
            source="env",
            build_hint=hint,
        )

    for parts in _WORKSPACE_CANDIDATES[name]:
        candidate = root.joinpath(*parts)
        if _is_executable_file(candidate):
            return EngineInfo(
                name=name,
                available=True,
                executable=str(candidate.resolve()),
                modes=modes,
                source="workspace",
                build_hint=None,
            )

    search_path = environ.get("PATH", "")
    if search_path:
        found = shutil.which(_BIN_NAMES[name], path=search_path)
        if found:
            candidate = Path(found)
            if _is_executable_file(candidate):
                return EngineInfo(
                    name=name,
                    available=True,
                    executable=str(candidate.resolve()),
                    modes=modes,
                    source="path",
                    build_hint=None,
                )

    return EngineInfo(
        name=name,
        available=False,
        executable=None,
        modes=modes,
        source=None,
        build_hint=hint,
    )


def discover_engines(
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> list[EngineInfo]:
    """Discover all known engines in canonical order (python, rust, cpp)."""
    return [discover_engine(name, env=env, repo_root=repo_root) for name in RUN_ENGINES]


def resolve_engine(
    choice: str,
    *,
    mode: str = "run",
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    engine_bin: str | Path | None = None,
    require_fault_injection: bool = False,
) -> EngineInfo:
    """Resolve an explicit or 'auto' engine choice for 'run' or 'mock' mode."""
    if mode not in ("run", "mock"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'run' or 'mock'")

    valid_choices = RUN_ENGINE_CHOICES if mode == "run" else MOCK_ENGINE_CHOICES
    if choice not in valid_choices:
        raise ValueError(
            f"unsupported engine {choice!r} for mode {mode!r}; expected one of {valid_choices}"
        )

    if engine_bin is not None and choice in ("auto", "python"):
        raise ValueError(f"--engine-bin cannot be used with --engine {choice!r}")

    if choice == "auto":
        if mode == "mock" and require_fault_injection:
            return discover_engine("python", env=env, repo_root=repo_root)
        order = AUTO_RUN_ORDER if mode == "run" else AUTO_MOCK_ORDER
        for candidate_name in order:
            info = discover_engine(candidate_name, env=env, repo_root=repo_root)
            if info.available and mode in info.modes:
                return info
        return discover_engine("python", env=env, repo_root=repo_root)

    if mode == "mock" and choice == "rust" and require_fault_injection:
        raise EngineUnavailableError(
            "engine 'rust' mock does not support --fail-rate or --disconnect-after-tokens; "
            "use --engine python"
        )

    info = discover_engine(choice, env=env, repo_root=repo_root, engine_bin=engine_bin)
    if mode not in info.modes:
        raise EngineUnavailableError(f"engine {choice!r} does not support {mode!r} mode")

    if not info.available:
        environ = os.environ if env is None else env
        hint = info.build_hint or BUILD_HINTS.get(choice, "")
        detail = ""
        if info.source == "override":
            detail = f" (--engine-bin '{engine_bin}' is not an executable file)"
        elif info.source == "env":
            env_var = ENV_BIN_VARS[choice]
            detail = f" ({env_var}='{environ.get(env_var, '')}' is not an executable file)"
        hint_suffix = f"; build it with: {hint}" if hint else ""
        raise EngineUnavailableError(f"engine '{choice}' is unavailable{detail}{hint_suffix}")

    return info


def build_run_command(
    engine: EngineInfo,
    *,
    scenario_path: str | Path,
    target_url: str,
    out_path: str | Path,
    api_key: str | None = None,
) -> list[str]:
    """Build subprocess argv for an external 'run' engine."""
    if engine.name not in ("rust", "cpp"):
        raise ValueError(
            f"build_run_command only supports external engines ('rust', 'cpp'), got {engine.name!r}"
        )
    if not engine.available or not engine.executable:
        raise EngineUnavailableError(f"engine {engine.name!r} is unavailable")

    cmd = [
        engine.executable,
        "run",
        "--scenario",
        str(scenario_path),
        "--target",
        target_url,
        "--out",
        str(out_path),
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def run_with_engine(
    engine: EngineInfo,
    *,
    scenario_path: str | Path,
    target_url: str,
    out_path: str | Path,
    api_key: str | None = None,
) -> BenchmarkReport:
    """Execute a benchmark using the resolved engine and return a validated BenchmarkReport."""
    scenario = load_scenario(scenario_path)
    output_path = Path(out_path)

    if engine.name == "python":
        report = asyncio.run(run_benchmark(scenario, target_url, api_key=api_key))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = redact_value(report.to_dict(), api_key)
        output_text = redact_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", api_key
        )
        output_path.write_text(output_text, encoding="utf-8")
        return BenchmarkReport.from_dict(payload) if api_key else report

    if engine.name in ("rust", "cpp"):
        cmd = build_run_command(
            engine,
            scenario_path=scenario_path,
            target_url=target_url,
            out_path=output_path,
            api_key=api_key,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        total_requests = scenario.num_requests + scenario.warmup_requests
        subprocess_timeout_s = min(
            86_400.0,
            max(60.0, total_requests * scenario.timeout_s + 30.0),
        )
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=subprocess_timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(
                _redact_secret(
                    f"engine '{engine.name}' timed out after {subprocess_timeout_s:.1f}s",
                    api_key,
                )
            ) from exc
        except OSError as exc:
            raise EngineExecutionError(
                f"failed to launch engine '{engine.name}': {_redact_secret(str(exc), api_key)}"
            ) from exc

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
            raise EngineExecutionError(
                f"engine '{engine.name}' exited with code {completed.returncode}: "
                f"{_redact_secret(detail, api_key)}"
            )

        if not output_path.is_file():
            raise EngineExecutionError(
                f"engine '{engine.name}' exited 0 but did not write report at {output_path}"
            )
        try:
            raw = output_path.read_text(encoding="utf-8")
        except OSError as exc:
            detail = (
                f"cannot read report produced by engine '{engine.name}' "
                f"at {output_path}: {exc}"
            )
            raise EngineExecutionError(_redact_secret(detail, api_key)) from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            detail = (
                f"report produced by engine '{engine.name}' "
                f"at {output_path} is not valid JSON: {exc}"
            )
            raise EngineExecutionError(_redact_secret(detail, api_key)) from exc

        if not isinstance(data, dict):
            raise EngineExecutionError(
                _redact_secret(
                    f"report produced by engine '{engine.name}' must be a JSON object, "
                    f"got {type(data).__name__}",
                    api_key,
                )
            )

        try:
            validated = BenchmarkReport.from_dict(data)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise EngineExecutionError(
                _redact_secret(
                    f"report produced by engine '{engine.name}' has a missing or invalid field: "
                    f"{exc!r}",
                    api_key,
                )
            ) from exc

        if api_key:
            redacted = redact_value(data, api_key)
            if redacted != data:
                output_text = redact_text(
                    json.dumps(redacted, indent=2, ensure_ascii=False) + "\n", api_key
                )
                output_path.write_text(output_text, encoding="utf-8")
                return BenchmarkReport.from_dict(redacted)
        return validated

    raise ValueError(f"unsupported engine {engine.name!r}")


def build_mock_command(engine: EngineInfo, config: MockConfig) -> list[str]:
    """Build subprocess argv for an external 'mock' engine."""
    if engine.name != "rust" or not engine.available or not engine.executable:
        raise EngineUnavailableError(
            f"build_mock_command requires an available 'rust' engine, got {engine.name!r}"
        )
    if config.fail_rate != 0.0 or config.disconnect_after_tokens is not None:
        raise EngineUnavailableError(
            "engine 'rust' mock does not support --fail-rate or --disconnect-after-tokens"
        )
    return [
        engine.executable,
        "mock",
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--ttft-ms",
        str(config.ttft_ms),
        "--itl-ms",
        str(config.itl_ms),
        "--output-tokens",
        str(config.default_output_tokens),
        "--prefix-factor",
        str(config.prefix_cache_ttft_factor),
    ]


def _terminate_process(proc: subprocess.Popen[Any]) -> None:
    """Best-effort graceful termination of a child process, escalating to SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except OSError:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def serve_mock_subprocess(engine: EngineInfo, config: MockConfig) -> int:
    """Run an external mock server subprocess until interrupted and return its exit code."""
    cmd = build_mock_command(engine, config)
    try:
        proc = subprocess.Popen(cmd)
    except OSError as exc:
        raise EngineExecutionError(f"failed to launch mock engine '{engine.name}': {exc}") from exc

    signaled = False
    previous_handlers: dict[signal.Signals, Any] = {}

    def _forward_signal(_signum: int, _frame: Any) -> None:
        nonlocal signaled
        signaled = True
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.signal(sig, _forward_signal)
        except (ValueError, OSError):
            pass

    try:
        try:
            proc.wait()
        except KeyboardInterrupt:
            signaled = True
            _terminate_process(proc)
    finally:
        for sig, prev in previous_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        _terminate_process(proc)

    if proc.returncode == 0:
        return 0
    if signaled and proc.returncode in (0, -signal.SIGTERM, -signal.SIGINT):
        return 0
    return 1
