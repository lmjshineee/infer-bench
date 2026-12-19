"""Real OpenAI-compatible target probe, llama-server lifecycle, and trace runner (V7A)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import socket
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal
from urllib.parse import urlsplit

import aiohttp

from infer_bench._redaction import redact_text, redact_value
from infer_bench.metrics import aggregate_report
from infer_bench.runner import SSELineTooLongError, SSEStreamDecoder, _cancel_pending
from infer_bench.scenario import generate_prompts, generate_warmup_prompts
from infer_bench.schemas import (
    BenchmarkTrace,
    DatasetSample,
    RequestRecord,
    RequestTraceRecord,
    ScenarioConfig,
    TargetInfo,
    TraceProvenance,
)

TRACE_SCHEMA_VERSION = "1.0"
TtftMode = Literal["first_non_empty", "content_only"]

_TTFT_MODES = frozenset(("first_non_empty", "content_only"))
_SHA256_CHUNK_SIZE = 1024 * 1024
_CONNECTOR_UNLIMITED = 0
_DISPATCH_YIELD_EVERY = 32
_JSON_SEPARATORS = (",", ":")
_DONE_SENTINEL = "[DONE]"
_VERSION_TIMEOUT_S = 1.0
_STOP_TIMEOUT_S = 5.0
_POLL_INTERVAL_S = 0.05


# --------------------------------------------------------------------------- validation / redaction


def _redact(text: str, api_key: str | None) -> str:
    return redact_text(text, api_key)


def _validate_base_url(target_url: str) -> str:
    if (
        not isinstance(target_url, str)
        or not target_url
        or target_url.strip() != target_url
        or any(char.isspace() for char in target_url)
    ):
        raise ValueError(f"target_url must be a non-empty http(s) URL, got {target_url!r}")
    parts = urlsplit(target_url)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError(f"target_url must be a non-empty http(s) URL, got {target_url!r}")
    return target_url


def _require_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _build_headers(
    api_key: str | None,
    extra_headers: Mapping[str, str] | None,
    *,
    defaults: Mapping[str, str] | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = dict(defaults or {})
    if extra_headers is not None:
        if not isinstance(extra_headers, Mapping):
            raise ValueError(
                f"extra_headers must be a mapping, got {type(extra_headers).__name__}"
            )
        for name, value in extra_headers.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"extra_headers name must be non-empty, got {name!r}")
            if not isinstance(value, str):
                raise ValueError(f"extra_headers[{name!r}] must be a string, got {value!r}")
            if (
                "\r" in name
                or "\n" in name
                or "\x00" in name
                or "\r" in value
                or "\n" in value
                or "\x00" in value
            ):
                raise ValueError("extra_headers must not contain CR, LF, or NUL characters")
            for existing_key in [key for key in headers if key.lower() == name.lower()]:
                del headers[existing_key]
            headers[name] = value
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError(f"api_key must be a string or None, got {api_key!r}")
    if api_key:
        if "\r" in api_key or "\n" in api_key or "\x00" in api_key:
            raise ValueError("api_key must not contain CR, LF, or NUL characters")
        for existing_key in [key for key in headers if key.lower() == "authorization"]:
            del headers[existing_key]
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


# --------------------------------------------------------------------------- endpoint resolution


def resolve_openai_endpoint(target_url: str, suffix: str) -> str:
    """Resolve an OpenAI v1 endpoint without duplicating '/v1'."""
    _validate_base_url(target_url)
    if not isinstance(suffix, str):
        raise ValueError(f"suffix must be a string, got {suffix!r}")
    base = target_url.rstrip("/")
    clean_suffix = suffix.lstrip("/")
    if base.endswith("/v1"):
        return f"{base}/{clean_suffix}"
    return f"{base}/v1/{clean_suffix}"


def resolve_server_root_endpoint(target_url: str, path: str) -> str:
    """Resolve a server root endpoint (e.g. /health or /slots), stripping trailing /v1."""
    _validate_base_url(target_url)
    if not isinstance(path, str):
        raise ValueError(f"path must be a string, got {path!r}")
    base = target_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    clean_path = path.lstrip("/")
    return f"{base}/{clean_path}"


def compute_file_sha256(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA256_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- llama-server


@dataclass(slots=True)
class LlamaServerConfig:
    """Launch parameters for a managed local llama-server instance."""

    model_path: str | Path
    host: str = "127.0.0.1"
    port: int = 8099
    parallel: int = 8
    ctx_size: int = 16384
    gpu_layers: int = 99
    cache_prompt: bool = True
    slots: bool = True
    alias: str | None = None
    api_key: str | None = None
    executable: str = "llama-server"
    startup_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        _validate_llama_server_config(self)


def _reject_control_chars(value: str, name: str) -> None:
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"{name} must not contain CR, LF, or NUL characters")


def _validate_llama_server_config(config: LlamaServerConfig) -> None:
    if not isinstance(config.model_path, str | Path) or not str(config.model_path).strip():
        raise ValueError("model_path must be a non-empty path")
    _reject_control_chars(str(config.model_path), "model_path")
    _validate_non_empty_str(config.host, "host")
    _reject_control_chars(config.host, "host")
    _require_int(config.port, "port", minimum=1)
    if config.port > 65535:
        raise ValueError(f"port must be <= 65535, got {config.port}")
    _require_int(config.parallel, "parallel", minimum=1)
    _require_int(config.ctx_size, "ctx_size", minimum=1)
    _require_int(config.gpu_layers, "gpu_layers", minimum=0)
    if not isinstance(config.cache_prompt, bool):
        raise ValueError(f"cache_prompt must be a boolean, got {config.cache_prompt!r}")
    if not isinstance(config.slots, bool):
        raise ValueError(f"slots must be a boolean, got {config.slots!r}")
    if config.alias is not None:
        if not isinstance(config.alias, str):
            raise ValueError(f"alias must be a string or None, got {config.alias!r}")
        _reject_control_chars(config.alias, "alias")
    if config.api_key is not None:
        if not isinstance(config.api_key, str):
            raise ValueError(f"api_key must be a string or None, got {config.api_key!r}")
        _reject_control_chars(config.api_key, "api_key")
    _validate_non_empty_str(config.executable, "executable")
    _reject_control_chars(config.executable, "executable")
    _require_positive_number(config.startup_timeout_s, "startup_timeout_s")


def build_llama_server_command(config: LlamaServerConfig) -> list[str]:
    """Build deterministic argv for launching llama-server."""
    _validate_llama_server_config(config)
    command = [
        config.executable,
        "-m",
        str(config.model_path),
        "--host",
        config.host,
        "--port",
        str(config.port),
        "-np",
        str(config.parallel),
        "-c",
        str(config.ctx_size),
        "-ngl",
        str(config.gpu_layers),
        "--cache-prompt" if config.cache_prompt else "--no-cache-prompt",
        "--slots" if config.slots else "--no-slots",
    ]
    if config.alias:
        command.extend(["--alias", config.alias])
    if config.api_key:
        command.extend(["--api-key", config.api_key])
    return command


def _connect_host_for(host: str) -> str:
    cleaned = host.strip()
    if cleaned in ("0.0.0.0", "::", "[::]", ""):
        return "127.0.0.1"
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned[1:-1]
    return cleaned


def _check_port_available(host: str, port: int) -> None:
    connect_host = _connect_host_for(host)
    try:
        sock = socket.create_connection((connect_host, port), timeout=0.2)
    except OSError:
        return
    sock.close()
    raise RuntimeError(f"port {port} on {connect_host} is already in use")


class LlamaServerProcess:
    """Async lifecycle manager for a local llama-server subprocess."""

    def __init__(self, config: LlamaServerConfig) -> None:
        self.config = config
        self._provenance: TraceProvenance | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_file: IO[bytes] | None = None

    @property
    def base_url(self) -> str:
        host = _connect_host_for(self.config.host)
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.config.port}"

    @property
    def provenance(self) -> TraceProvenance | None:
        return self._provenance

    def _read_stderr_tail(self) -> str:
        handle = self._stderr_file
        if handle is None:
            return ""
        try:
            handle.flush()
            handle.seek(0)
            raw = handle.read()
        except OSError:
            return ""
        if not raw:
            return ""
        text = " ".join(raw.decode("utf-8", "replace").split())
        if len(text) > 512:
            text = text[-512:]
        return _redact(text, self.config.api_key)

    def _close_stderr_file(self) -> None:
        handle, self._stderr_file = self._stderr_file, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass

    async def start(self) -> TraceProvenance:
        _validate_llama_server_config(self.config)
        if self._process is not None and self._process.returncode is None:
            raise RuntimeError("llama-server process is already running")
        self._provenance = None
        await asyncio.to_thread(_check_port_available, self.config.host, self.config.port)
        command = build_llama_server_command(self.config)
        stderr_file = tempfile.TemporaryFile(mode="w+b")
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=stderr_file,
            )
        except OSError as exc:
            stderr_file.close()
            raise RuntimeError(
                _redact(f"failed to launch llama-server: {exc}", self.config.api_key)
            ) from exc
        except BaseException:
            stderr_file.close()
            raise
        self._stderr_file = stderr_file
        self._process = process
        try:
            await self._wait_until_ready(process)
            model_sha256 = await asyncio.to_thread(compute_file_sha256, self.config.model_path)
            runtime_version = await self._probe_version()
            server_args: dict[str, Any] = {
                "executable": self.config.executable,
                "host": self.config.host,
                "port": self.config.port,
                "parallel": self.config.parallel,
                "ctx_size": self.config.ctx_size,
                "gpu_layers": self.config.gpu_layers,
                "cache_prompt": self.config.cache_prompt,
                "slots": self.config.slots,
            }
            if self.config.alias:
                server_args["alias"] = self.config.alias
            provenance = TraceProvenance(
                source="measured",
                runtime="llama-server",
                runtime_version=runtime_version,
                model=self.config.alias or Path(self.config.model_path).stem,
                model_path=str(self.config.model_path),
                model_sha256=model_sha256,
                server_args=server_args,
                temperature=None,
                cache_prompt=self.config.cache_prompt,
                ttft_mode="first_non_empty",
            )
        except BaseException:
            if self._process is process:
                self._process = None
            try:
                await self._terminate_process(process)
            finally:
                self._close_stderr_file()
            raise
        self._provenance = provenance
        return provenance

    async def _wait_until_ready(self, process: asyncio.subprocess.Process) -> None:
        health_url = resolve_server_root_endpoint(self.base_url, "/health")
        headers = _build_headers(
            self.config.api_key,
            None,
            defaults={"Accept": "application/json"},
        )
        deadline = time.monotonic() + float(self.config.startup_timeout_s)
        last_detail = ""
        async with aiohttp.ClientSession() as session:
            while True:
                if process.returncode is not None:
                    stderr_tail = self._read_stderr_tail()
                    suffix = f"; stderr: {stderr_tail}" if stderr_tail else ""
                    raise RuntimeError(
                        _redact(
                            "llama-server exited before becoming ready "
                            f"(exit code {process.returncode}){suffix}",
                            self.config.api_key,
                        )
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    stderr_tail = self._read_stderr_tail()
                    detail_parts = []
                    if last_detail:
                        detail_parts.append(last_detail)
                    if stderr_tail:
                        detail_parts.append(f"stderr: {stderr_tail}")
                    detail = f" ({'; '.join(detail_parts)})" if detail_parts else ""
                    raise RuntimeError(
                        _redact(
                            "llama-server did not become ready within "
                            f"{self.config.startup_timeout_s} seconds{detail}",
                            self.config.api_key,
                        )
                    )
                request_timeout = aiohttp.ClientTimeout(total=min(remaining, 1.0))
                try:
                    async with session.get(
                        health_url, headers=headers, timeout=request_timeout
                    ) as response:
                        await response.read()
                        if 200 <= response.status < 300:
                            await asyncio.sleep(0.01)
                            if process.returncode is not None:
                                stderr_tail = self._read_stderr_tail()
                                suffix = f"; stderr: {stderr_tail}" if stderr_tail else ""
                                raise RuntimeError(
                                    _redact(
                                        "llama-server exited before becoming ready "
                                        f"(exit code {process.returncode}){suffix}",
                                        self.config.api_key,
                                    )
                                )
                            return
                        last_detail = f"health status {response.status}"
                except (TimeoutError, aiohttp.ClientError, OSError) as exc:
                    last_detail = _redact(f"{type(exc).__name__}: {exc}", self.config.api_key)
                if process.returncode is not None:
                    stderr_tail = self._read_stderr_tail()
                    suffix = f"; stderr: {stderr_tail}" if stderr_tail else ""
                    raise RuntimeError(
                        _redact(
                            "llama-server exited before becoming ready "
                            f"(exit code {process.returncode}){suffix}",
                            self.config.api_key,
                        )
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    continue
                await asyncio.sleep(min(_POLL_INTERVAL_S, remaining))

    async def _probe_version(self) -> str | None:
        try:
            process = await asyncio.create_subprocess_exec(
                self.config.executable,
                "--version",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError:
            return None
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=_VERSION_TIMEOUT_S
            )
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.communicate(), timeout=1.0)
            except TimeoutError:
                await process.wait()
            return None
        except BaseException:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            raise
        if process.returncode != 0:
            return None
        text = stdout.decode("utf-8", "replace").strip()
        if not text:
            text = stderr.decode("utf-8", "replace").strip()
        if not text:
            return None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
        return None

    async def _terminate_process(self, process: asyncio.subprocess.Process) -> None:
        try:
            if process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=_STOP_TIMEOUT_S)
                except TimeoutError:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
            else:
                await process.wait()
        except BaseException:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            raise

    async def stop(self) -> None:
        process, self._process = self._process, None
        try:
            if process is not None:
                await self._terminate_process(process)
        finally:
            self._close_stderr_file()

    async def __aenter__(self) -> LlamaServerProcess:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()


# --------------------------------------------------------------------------- target probing


async def _fetch_models(
    session: aiohttp.ClientSession,
    url: str,
    headers: Mapping[str, str],
    api_key: str | None,
) -> list[str]:
    try:
        async with session.get(url, headers=headers) as response:
            status = response.status
            body = await response.read()
    except (TimeoutError, aiohttp.ClientError, OSError) as exc:
        raise RuntimeError(
            _redact(f"failed to probe models endpoint {url}: {exc}", api_key)
        ) from exc
    if not 200 <= status < 300:
        raise RuntimeError(_redact(f"models endpoint returned HTTP {status}", api_key))
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(_redact(f"models endpoint returned invalid JSON: {exc}", api_key)) from exc
    if not isinstance(payload, dict):
        raise ValueError(_redact("models response must be a JSON object", api_key))
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError(_redact("models response is missing a list 'data' field", api_key))
    models: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(_redact("models data entries must be JSON objects", api_key))
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(_redact("models data entry is missing a string 'id'", api_key))
        models.append(model_id)
    return models


async def _probe_endpoint(
    session: aiohttp.ClientSession,
    url: str,
    headers: Mapping[str, str],
) -> tuple[int | None, Any | None]:
    try:
        async with session.get(url, headers=headers) as response:
            status = response.status
            body = await response.read()
    except (TimeoutError, aiohttp.ClientError, OSError):
        return None, None
    try:
        parsed = json.loads(body) if body else None
    except (ValueError, UnicodeError):
        parsed = None
    return status, parsed


def _slot_is_idle(slot: Any) -> bool:
    if not isinstance(slot, dict):
        return False
    if slot.get("is_processing") is False:
        return True
    state = slot.get("state")
    return isinstance(state, int) and not isinstance(state, bool) and state == 0


async def probe_target(
    target_url: str,
    *,
    api_key: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    timeout_s: float = 5.0,
) -> TargetInfo:
    """Probe /v1/models (required) plus optional /health and /slots endpoints."""
    timeout = _require_positive_number(timeout_s, "timeout_s")
    models_url = resolve_openai_endpoint(target_url, "models")
    health_url = resolve_server_root_endpoint(target_url, "/health")
    slots_url = resolve_server_root_endpoint(target_url, "/slots")
    headers = _build_headers(
        api_key,
        extra_headers,
        defaults={"Accept": "application/json"},
    )
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        models = await _fetch_models(session, models_url, headers, api_key)
        health_status, raw_health = await _probe_endpoint(session, health_url, headers)
        slots_status, slots_payload = await _probe_endpoint(session, slots_url, headers)

    healthy = (
        health_status is None
        or 200 <= health_status < 300
        or health_status in (404, 405, 501)
    )
    runtime = "openai-compatible"
    raw_health_dict = raw_health if isinstance(raw_health, dict) else None
    slots_total: int | None = None
    slots_idle: int | None = None
    if (
        slots_status is not None
        and 200 <= slots_status < 300
        and isinstance(slots_payload, list)
    ):
        runtime = "llama-server"
        slots_total = len(slots_payload)
        slots_idle = sum(1 for slot in slots_payload if _slot_is_idle(slot))
    return TargetInfo(
        target_url=target_url,
        models=models,
        healthy=healthy,
        runtime=runtime,
        slots_total=slots_total,
        slots_idle=slots_idle,
        raw_health=raw_health_dict,
    )


# --------------------------------------------------------------------------- streaming trace runner


class _MalformedChunkError(ValueError):
    """An SSE frame was valid JSON but not a chat.completion.chunk-shaped object."""


@dataclass(slots=True)
class _ParsedEvent:
    reasoning: str | None = None
    content: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    timings_cache_n: int | None = None


@dataclass(slots=True)
class _PlannedRequest:
    request_id: str
    messages: list[dict[str, str]]
    prefix_group: str | None


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _MalformedChunkError(f"{name} must be a non-negative integer")
    return value


def _parse_event(event: Any) -> _ParsedEvent:
    if not isinstance(event, dict):
        raise _MalformedChunkError("chunk payload must be a JSON object")
    parsed = _ParsedEvent()

    choices = event.get("choices")
    if choices is not None:
        if not isinstance(choices, list):
            raise _MalformedChunkError("choices must be a list")
        if choices:
            first = choices[0]
            if not isinstance(first, dict):
                raise _MalformedChunkError("choices[0] must be an object")
            delta = first.get("delta")
            if delta is not None:
                if not isinstance(delta, dict):
                    raise _MalformedChunkError("choices[0].delta must be an object")
                reasoning_value: str | None = None
                for key in ("reasoning_content", "reasoning"):
                    if key not in delta:
                        continue
                    candidate = delta[key]
                    if candidate is None:
                        continue
                    if not isinstance(candidate, str):
                        raise _MalformedChunkError(
                            f"choices[0].delta.{key} must be a string"
                        )
                    if candidate:
                        reasoning_value = candidate
                        break
                parsed.reasoning = reasoning_value
                content = delta.get("content")
                if content is not None:
                    if not isinstance(content, str):
                        raise _MalformedChunkError("choices[0].delta.content must be a string")
                    parsed.content = content or None

    usage = event.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise _MalformedChunkError("usage must be an object")
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is not None:
            parsed.prompt_tokens = _non_negative_int(prompt_tokens, "usage.prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if completion_tokens is not None:
            parsed.completion_tokens = _non_negative_int(
                completion_tokens, "usage.completion_tokens"
            )
        details = usage.get("prompt_tokens_details")
        if details is not None:
            if not isinstance(details, dict):
                raise _MalformedChunkError("usage.prompt_tokens_details must be an object")
            cached_tokens = details.get("cached_tokens")
            if cached_tokens is not None:
                parsed.cached_tokens = _non_negative_int(
                    cached_tokens, "usage.prompt_tokens_details.cached_tokens"
                )

    timings = event.get("timings")
    if timings is not None:
        if not isinstance(timings, dict):
            raise _MalformedChunkError("timings must be an object")
        cache_n = timings.get("cache_n")
        if cache_n is not None:
            parsed.timings_cache_n = _non_negative_int(cache_n, "timings.cache_n")
    return parsed


def _failure_record(
    *,
    request_id: str,
    arrival_offset_ms: float,
    prefix_group: str | None,
    error_type: str,
    status_code: int | None = None,
) -> RequestTraceRecord:
    return RequestTraceRecord(
        request_id=request_id,
        arrival_offset_ms=arrival_offset_ms,
        ok=False,
        output_tokens=0,
        prefix_group=prefix_group,
        error_type=error_type,
        status_code=status_code,
    )


async def _stream_once(
    session: aiohttp.ClientSession,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: aiohttp.ClientTimeout,
    *,
    request_id: str,
    arrival_offset_ms: float,
    prefix_group: str | None,
    ttft_mode: TtftMode,
) -> RequestTraceRecord:
    started = time.perf_counter()
    saw_body = False
    try:
        async with session.post(url, data=body, headers=headers, timeout=timeout) as response:
            status = response.status
            if not 200 <= status < 300:
                return _failure_record(
                    request_id=request_id,
                    arrival_offset_ms=arrival_offset_ms,
                    prefix_group=prefix_group,
                    error_type=f"http_{status}",
                    status_code=status,
                )

            decoder = SSEStreamDecoder()
            content_stream = response.content
            first_token_at: float | None = None
            last_token_at: float | None = None
            first_content_at: float | None = None
            itl_ms: list[float] = []
            reasoning_chunks = 0
            content_chunks = 0
            timed_chunks = 0
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            usage_cached_tokens: int | None = None
            timings_cache_n: int | None = None
            done_at: float | None = None
            done_seen = False

            def register_token(timestamp: float) -> None:
                nonlocal first_token_at, last_token_at, timed_chunks
                if first_token_at is None:
                    first_token_at = timestamp
                elif last_token_at is not None:
                    itl_ms.append((timestamp - last_token_at) * 1000.0)
                last_token_at = timestamp
                timed_chunks += 1

            while True:
                chunk = await content_stream.readany()
                if not chunk:
                    break
                saw_body = True
                try:
                    frames = decoder.feed(chunk)
                except SSELineTooLongError:
                    return _failure_record(
                        request_id=request_id,
                        arrival_offset_ms=arrival_offset_ms,
                        prefix_group=prefix_group,
                        error_type="invalid_payload",
                        status_code=status,
                    )
                for data in frames:
                    if data == _DONE_SENTINEL:
                        done_at = time.perf_counter()
                        done_seen = True
                        break
                    try:
                        event = json.loads(data)
                        parsed = _parse_event(event)
                    except json.JSONDecodeError:
                        return _failure_record(
                            request_id=request_id,
                            arrival_offset_ms=arrival_offset_ms,
                            prefix_group=prefix_group,
                            error_type="invalid_json",
                            status_code=status,
                        )
                    except _MalformedChunkError:
                        return _failure_record(
                            request_id=request_id,
                            arrival_offset_ms=arrival_offset_ms,
                            prefix_group=prefix_group,
                            error_type="invalid_payload",
                            status_code=status,
                        )
                    if parsed.prompt_tokens is not None:
                        prompt_tokens = parsed.prompt_tokens
                    if parsed.completion_tokens is not None:
                        completion_tokens = parsed.completion_tokens
                    if parsed.cached_tokens is not None:
                        usage_cached_tokens = parsed.cached_tokens
                    if parsed.timings_cache_n is not None:
                        timings_cache_n = parsed.timings_cache_n
                    if parsed.reasoning is not None:
                        reasoning_chunks += 1
                    if ttft_mode == "first_non_empty":
                        if parsed.reasoning is not None or parsed.content is not None:
                            now = time.perf_counter()
                            if parsed.content is not None:
                                content_chunks += 1
                                if first_content_at is None:
                                    first_content_at = now
                            register_token(now)
                    elif parsed.content is not None:
                        content_chunks += 1
                        now = time.perf_counter()
                        if first_content_at is None:
                            first_content_at = now
                        register_token(now)
                if done_seen:
                    break

            if done_at is None:
                return _failure_record(
                    request_id=request_id,
                    arrival_offset_ms=arrival_offset_ms,
                    prefix_group=prefix_group,
                    error_type="incomplete_stream",
                    status_code=status,
                )
            if completion_tokens is not None:
                final_tokens = completion_tokens
            elif ttft_mode == "first_non_empty":
                final_tokens = reasoning_chunks + content_chunks
            else:
                final_tokens = content_chunks
            cached_tokens = (
                usage_cached_tokens if usage_cached_tokens is not None else timings_cache_n
            )
            ttft_ms = (
                (first_token_at - started) * 1000.0 if first_token_at is not None else None
            )
            first_content_ms = (
                (first_content_at - started) * 1000.0
                if first_content_at is not None
                else None
            )
            tpot_ms: float | None = None
            if (
                timed_chunks >= 2
                and first_token_at is not None
                and last_token_at is not None
            ):
                denom_tokens = (
                    content_chunks
                    if (ttft_mode == "content_only" and reasoning_chunks > 0)
                    else final_tokens
                )
                if denom_tokens > 1:
                    tpot_ms = (last_token_at - first_token_at) * 1000.0 / (denom_tokens - 1)
            return RequestTraceRecord(
                request_id=request_id,
                arrival_offset_ms=arrival_offset_ms,
                ok=True,
                prompt_tokens=prompt_tokens,
                output_tokens=final_tokens,
                cached_tokens=cached_tokens,
                ttft_ms=ttft_ms,
                first_content_ms=first_content_ms,
                tpot_ms=tpot_ms,
                itl_ms=itl_ms,
                e2e_ms=(done_at - started) * 1000.0,
                reasoning_chunks=reasoning_chunks,
                content_chunks=content_chunks,
                prefix_group=prefix_group,
                prefix_tokens=None,
                error_type=None,
                status_code=status,
            )
    except TimeoutError:
        return _failure_record(
            request_id=request_id,
            arrival_offset_ms=arrival_offset_ms,
            prefix_group=prefix_group,
            error_type="timeout",
        )
    except (aiohttp.ClientError, OSError):
        error_type = "incomplete_stream" if saw_body else "client_error"
        return _failure_record(
            request_id=request_id,
            arrival_offset_ms=arrival_offset_ms,
            prefix_group=prefix_group,
            error_type=error_type,
        )


async def _run_guarded(
    semaphore: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: aiohttp.ClientTimeout,
    *,
    request_id: str,
    benchmark_started: float | None,
    prefix_group: str | None,
    ttft_mode: TtftMode,
) -> RequestTraceRecord:
    async with semaphore:
        arrival_offset_ms = (
            max(0.0, (time.perf_counter() - benchmark_started) * 1000.0)
            if benchmark_started is not None
            else 0.0
        )
        try:
            return await _stream_once(
                session,
                url,
                body,
                headers,
                timeout,
                request_id=request_id,
                arrival_offset_ms=arrival_offset_ms,
                prefix_group=prefix_group,
                ttft_mode=ttft_mode,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return _failure_record(
                request_id=request_id,
                arrival_offset_ms=arrival_offset_ms,
                prefix_group=prefix_group,
                error_type=f"unexpected_{type(exc).__name__.lower()}",
            )


def _validate_scenario_for_run(scenario: ScenarioConfig) -> None:
    if not isinstance(scenario, ScenarioConfig):
        raise ValueError("scenario must be a ScenarioConfig")
    _require_int(scenario.num_requests, "num_requests", minimum=1)
    _require_int(scenario.max_concurrency, "max_concurrency", minimum=1)
    _require_int(scenario.max_tokens, "max_tokens", minimum=1)
    _require_positive_number(scenario.timeout_s, "timeout_s")
    if scenario.arrival_rate_rps is not None:
        _require_positive_number(scenario.arrival_rate_rps, "arrival_rate_rps")
    _require_int(scenario.warmup_requests, "warmup_requests", minimum=0)
    if not isinstance(scenario.include_usage, bool):
        raise ValueError(f"include_usage must be a boolean, got {scenario.include_usage!r}")
    _validate_non_empty_str(scenario.model, "model")


def _sample_messages(sample: DatasetSample) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if sample.system_prompt:
        messages.append({"role": "system", "content": sample.system_prompt})
    messages.append({"role": "user", "content": sample.prompt})
    return messages


def _validate_sample(sample: Any) -> DatasetSample:
    if not isinstance(sample, DatasetSample):
        raise ValueError("samples entries must be DatasetSample instances")
    if not isinstance(sample.prompt, str):
        raise ValueError(f"sample {sample.sample_id!r} prompt must be a string")
    if sample.system_prompt is not None and not isinstance(sample.system_prompt, str):
        raise ValueError(f"sample {sample.sample_id!r} system_prompt must be a string")
    if sample.prefix_group is not None and not isinstance(sample.prefix_group, str):
        raise ValueError(f"sample {sample.sample_id!r} prefix_group must be a string")
    if not isinstance(sample.sample_id, str) or not sample.sample_id:
        raise ValueError("sample_id must be a non-empty string")
    return sample


def _encode_body(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    include_usage: bool,
    temperature: float | None,
    cache_prompt: bool | None,
) -> bytes:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    if temperature is not None:
        payload["temperature"] = temperature
    if cache_prompt is not None:
        payload["cache_prompt"] = cache_prompt
    return json.dumps(payload, separators=_JSON_SEPARATORS).encode("utf-8")


def _resolve_provenance(
    provenance: TraceProvenance | None,
    *,
    scenario: ScenarioConfig,
    temperature: float | None,
    cache_prompt: bool | None,
    ttft_mode: TtftMode,
) -> TraceProvenance:
    if provenance is not None:
        if not isinstance(provenance, TraceProvenance):
            raise ValueError("provenance must be a TraceProvenance or None")
        resolved = TraceProvenance.from_dict(provenance.to_dict())
        resolved.source = "measured"
        resolved.ttft_mode = ttft_mode
        if temperature is not None:
            resolved.temperature = temperature
        if cache_prompt is not None:
            resolved.cache_prompt = cache_prompt
        if not resolved.model:
            resolved.model = scenario.model
        return resolved
    return TraceProvenance(
        source="measured",
        runtime="openai-compatible",
        model=scenario.model,
        temperature=temperature,
        cache_prompt=cache_prompt,
        ttft_mode=ttft_mode,
    )


async def run_real_benchmark(
    scenario: ScenarioConfig,
    target_url: str,
    *,
    api_key: str | None = None,
    samples: Sequence[DatasetSample] | None = None,
    temperature: float | None = None,
    cache_prompt: bool | None = None,
    ttft_mode: TtftMode = "first_non_empty",
    provenance: TraceProvenance | None = None,
    include_usage: bool | None = None,
) -> BenchmarkTrace:
    """Run a streaming benchmark against a real OpenAI-compatible server and capture trace."""
    _validate_scenario_for_run(scenario)
    if ttft_mode not in _TTFT_MODES:
        raise ValueError(f"ttft_mode must be one of {sorted(_TTFT_MODES)}, got {ttft_mode!r}")
    if temperature is not None:
        temperature = _require_positive_number_or_zero(temperature)
    if cache_prompt is not None and not isinstance(cache_prompt, bool):
        raise ValueError(f"cache_prompt must be a boolean or None, got {cache_prompt!r}")
    if include_usage is not None and not isinstance(include_usage, bool):
        raise ValueError(f"include_usage must be a boolean or None, got {include_usage!r}")
    effective_include_usage = True if include_usage is None else include_usage

    endpoint_url = resolve_openai_endpoint(target_url, "chat/completions")
    headers = _build_headers(
        api_key,
        scenario.extra_headers,
        defaults={
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        },
    )
    resolved_provenance = _resolve_provenance(
        provenance,
        scenario=scenario,
        temperature=temperature,
        cache_prompt=cache_prompt,
        ttft_mode=ttft_mode,
    )

    main_planned: list[_PlannedRequest] = []
    warmup_planned: list[_PlannedRequest] = []
    if samples is not None:
        try:
            sample_list = list(samples)
        except TypeError as exc:
            raise ValueError("samples must be a sequence of DatasetSample") from exc
        if not sample_list:
            raise ValueError("samples must not be empty")
        validated_samples = [_validate_sample(sample) for sample in sample_list]
        seen_request_ids: set[str] = set()
        for sample in validated_samples:
            candidate_id = sample.sample_id
            if candidate_id in seen_request_ids:
                suffix = 2
                while f"{candidate_id}#{suffix}" in seen_request_ids:
                    suffix += 1
                candidate_id = f"{candidate_id}#{suffix}"
            seen_request_ids.add(candidate_id)
            main_planned.append(
                _PlannedRequest(
                    request_id=candidate_id,
                    messages=_sample_messages(sample),
                    prefix_group=sample.prefix_group,
                )
            )
        for index in range(scenario.warmup_requests):
            warmup_sample = validated_samples[index % len(validated_samples)]
            warmup_planned.append(
                _PlannedRequest(
                    request_id=f"warmup-{index:03d}",
                    messages=_sample_messages(warmup_sample),
                    prefix_group=warmup_sample.prefix_group,
                )
            )
    else:
        prompts = generate_prompts(scenario)
        for index, prompt in enumerate(prompts):
            main_planned.append(
                _PlannedRequest(
                    request_id=f"r{index:03d}",
                    messages=[{"role": "user", "content": prompt}],
                    prefix_group=None,
                )
            )
        for index, prompt in enumerate(generate_warmup_prompts(scenario)):
            warmup_planned.append(
                _PlannedRequest(
                    request_id=f"warmup-{index:03d}",
                    messages=[{"role": "user", "content": prompt}],
                    prefix_group=None,
                )
            )

    warmup_bodies = [
        _encode_body(
            model=scenario.model,
            messages=plan.messages,
            max_tokens=scenario.max_tokens,
            include_usage=effective_include_usage,
            temperature=temperature,
            cache_prompt=cache_prompt,
        )
        for plan in warmup_planned
    ]
    main_bodies = [
        _encode_body(
            model=scenario.model,
            messages=plan.messages,
            max_tokens=scenario.max_tokens,
            include_usage=effective_include_usage,
            temperature=temperature,
            cache_prompt=cache_prompt,
        )
        for plan in main_planned
    ]

    timeout = aiohttp.ClientTimeout(total=float(scenario.timeout_s))
    semaphore = asyncio.Semaphore(scenario.max_concurrency)
    connector = aiohttp.TCPConnector(
        limit=_CONNECTOR_UNLIMITED,
        limit_per_host=_CONNECTOR_UNLIMITED,
    )
    async with aiohttp.ClientSession(connector=connector) as session:
        if warmup_bodies:
            warmup_tasks: list[asyncio.Task[RequestTraceRecord]] = []
            try:
                for index, (plan, body) in enumerate(
                    zip(warmup_planned, warmup_bodies, strict=True)
                ):
                    if index % _DISPATCH_YIELD_EVERY == _DISPATCH_YIELD_EVERY - 1:
                        await asyncio.sleep(0)
                    warmup_tasks.append(
                        asyncio.create_task(
                            _run_guarded(
                                semaphore,
                                session,
                                endpoint_url,
                                body,
                                headers,
                                timeout,
                                request_id=plan.request_id,
                                benchmark_started=None,
                                prefix_group=plan.prefix_group,
                                ttft_mode=ttft_mode,
                            )
                        )
                    )
                await asyncio.gather(*warmup_tasks)
            except BaseException:
                await _cancel_pending(warmup_tasks)
                raise

        benchmark_started = time.perf_counter()
        tasks: list[asyncio.Task[RequestTraceRecord]] = []
        try:
            for index, (plan, body) in enumerate(zip(main_planned, main_bodies, strict=True)):
                if scenario.arrival_rate_rps is not None:
                    delay = (
                        benchmark_started + index / scenario.arrival_rate_rps
                    ) - time.perf_counter()
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                elif index % _DISPATCH_YIELD_EVERY == _DISPATCH_YIELD_EVERY - 1:
                    await asyncio.sleep(0)
                tasks.append(
                    asyncio.create_task(
                        _run_guarded(
                            semaphore,
                            session,
                            endpoint_url,
                            body,
                            headers,
                            timeout,
                            request_id=plan.request_id,
                            benchmark_started=benchmark_started,
                            prefix_group=plan.prefix_group,
                            ttft_mode=ttft_mode,
                        )
                    )
                )
            records = await asyncio.gather(*tasks)
        except BaseException:
            await _cancel_pending(tasks)
            raise
        duration_s = time.perf_counter() - benchmark_started
    request_records = [
        RequestRecord(
            ok=record.ok,
            ttft_ms=record.ttft_ms,
            itl_ms=list(record.itl_ms),
            e2e_ms=record.e2e_ms,
            output_tokens=record.output_tokens if record.ok else 0,
            error_type=record.error_type,
            status_code=record.status_code,
        )
        for record in records
    ]
    report = aggregate_report(scenario.name, target_url, request_records, duration_s)
    return BenchmarkTrace(
        schema_version=TRACE_SCHEMA_VERSION,
        scenario=scenario.name,
        target_url=target_url,
        provenance=resolved_provenance,
        report=report,
        requests=list(records),
    )


def _require_positive_number_or_zero(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"temperature must be a finite number >= 0, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"temperature must be a finite number >= 0, got {value!r}")
    return number


# --------------------------------------------------------------------------- trace IO


def write_trace(
    trace: BenchmarkTrace,
    out_path: str | Path,
    *,
    api_key: str | None = None,
) -> Path:
    """Serialize a BenchmarkTrace as UTF-8 JSON with secret redaction."""
    if not isinstance(trace, BenchmarkTrace):
        raise ValueError("trace must be a BenchmarkTrace")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError(f"api_key must be a string or None, got {api_key!r}")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(trace.to_dict(), api_key)
    text = redact_text(json.dumps(payload, ensure_ascii=False, indent=2), api_key)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_trace(path: str | Path) -> BenchmarkTrace:
    """Load and validate a BenchmarkTrace JSON file from disk."""
    trace_path = Path(path)
    raw_text = trace_path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"trace file {trace_path} is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"trace file {trace_path} must contain a JSON object")
    if data.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"trace file {trace_path} has unsupported schema_version "
            f"{data.get('schema_version')!r}"
        )
    try:
        return BenchmarkTrace.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"trace file {trace_path} has a missing or invalid field: {exc!r}"
        ) from exc
