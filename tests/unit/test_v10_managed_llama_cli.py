"""Unit and CLI tests for v0.4.0 managed local llama-server flags on ladder and prefix-ab."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import pytest

from infer_bench import cli
from infer_bench.ladder_runner import load_ladder_manifest, load_ladder_traces
from infer_bench.real_target import LlamaServerConfig
from infer_bench.schemas import PrefixCacheComparison

_FAKE_LLAMA_SERVER = """
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv[1:]:
    print("llama-server fake-v10.0")
    sys.exit(0)

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

host = arg("--host")
port = int(arg("--port"))
api_key = arg("--api-key") if "--api-key" in sys.argv else None
startup_log = STARTUP_LOG_PATH
argv_log = ARGV_LOG_PATH

with open(startup_log, "a", encoding="utf-8") as handle:
    handle.write(str(os.getpid()) + "\\n")
with open(argv_log, "w", encoding="utf-8") as handle:
    json.dump(sys.argv[1:], handle)

class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        if api_key is None:
            return True
        return self.headers.get("Authorization") == f"Bearer {api_key}"

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok"})
        elif self.path == "/v1/models":
            if not self._authorized():
                self.send_response(401)
                self.end_headers()
                return
            self._send_json({"object": "list", "data": [{"id": "qwen-fake"}]})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if not self._authorized():
            self.send_response(401)
            self.end_headers()
            return
        payload = json.loads(raw.decode("utf-8"))
        cache_on = bool(payload.get("cache_prompt"))
        time.sleep(0.004 if cache_on else 0.020)
        cached_tokens = 24 if cache_on else 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            },
        ]
        for frame in frames:
            self.wfile.write(f"data: {json.dumps(frame)}\\n\\n".encode())
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass

ThreadingHTTPServer((host, port), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_fake_server(tmp_path: Path) -> tuple[Path, Path, Path]:
    startup_log = tmp_path / "startup.log"
    argv_log = tmp_path / "argv.json"
    body = _FAKE_LLAMA_SERVER.replace("STARTUP_LOG_PATH", repr(str(startup_log))).replace(
        "ARGV_LOG_PATH", repr(str(argv_log))
    )
    executable = tmp_path / "fake-llama-server"
    executable.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    executable.chmod(0o755)
    return executable, startup_log, argv_log


def _write_scenario(path: Path, *, name: str) -> Path:
    path.write_text(
        "\n".join(
            [
                f"name: {name}",
                "model: qwen-fake",
                "num_requests: 2",
                "max_concurrency: 1",
                "prompt_chars: 128",
                "shared_prefix_ratio: 1.0",
                "max_tokens: 2",
                "timeout_s: 5.0",
                "seed: 42",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_cli_ladder_managed_llama_server_sha256_redaction_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v10-ladder-env-secret"
    monkeypatch.setenv("LLAMA_TEST_KEY", secret)
    executable, startup_log, argv_log = _write_fake_server(tmp_path)
    gguf_bytes = b"managed-ladder-gguf-payload"
    model_path = tmp_path / "qwen-fake.gguf"
    model_path.write_bytes(gguf_bytes)
    expected_sha256 = hashlib.sha256(gguf_bytes).hexdigest()
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name=f"managed-{secret}")
    port = _free_port()
    out_dir = tmp_path / "ladder-out"

    code = cli.main(
        [
            "ladder",
            "--scenario",
            str(scenario_path),
            "--concurrencies",
            "1,2",
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--llama-bin",
            str(executable),
            "--llama-port",
            str(port),
            "--llama-parallel",
            "2",
            "--llama-ctx-size",
            "1024",
            "--llama-gpu-layers",
            "0",
            "--llama-alias",
            "qwen-fake",
            "--llama-startup-timeout",
            "5.0",
            "--api-key-env",
            "LLAMA_TEST_KEY",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert f"model sha256: {expected_sha256}" in captured.out
    assert secret not in captured.out
    assert secret not in captured.err

    startup_pids = startup_log.read_text(encoding="utf-8").splitlines()
    assert len(startup_pids) == 1
    argv = json.loads(argv_log.read_text(encoding="utf-8"))
    for pair in (
        ["-m", str(model_path)],
        ["--port", str(port)],
        ["-np", "2"],
        ["-c", "1024"],
        ["-ngl", "0"],
        ["--alias", "qwen-fake"],
        ["--api-key", secret],
    ):
        idx = argv.index(pair[0])
        assert argv[idx + 1] == pair[1]

    manifest_path = out_dir / "manifest.json"
    manifest = load_ladder_manifest(manifest_path)
    assert manifest.provenance.runtime == "llama-server"
    assert manifest.provenance.model_sha256 == expected_sha256
    assert manifest.provenance.server_args["parallel"] == 2
    assert manifest.scenario == "managed-***"
    assert secret not in manifest_path.read_text(encoding="utf-8")

    traces = load_ladder_traces(manifest_path)
    assert list(traces.keys()) == [1, 2]
    for concurrency in (1, 2):
        assert traces[concurrency].report.completed_requests == 2
        assert secret not in (out_dir / "steps" / f"c{concurrency}_trace.json").read_text(
            encoding="utf-8"
        )

    with pytest.raises(ProcessLookupError):
        os.kill(int(startup_pids[0]), 0)


def test_cli_prefix_ab_managed_llama_server_and_html_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "sk-v10-prefix-ab-secret"
    executable, startup_log, argv_log = _write_fake_server(tmp_path)
    gguf_bytes = b"managed-prefix-ab-gguf-payload"
    model_path = tmp_path / "qwen-ab.gguf"
    model_path.write_bytes(gguf_bytes)
    expected_sha256 = hashlib.sha256(gguf_bytes).hexdigest()
    scenario_path = _write_scenario(tmp_path / "ab.yaml", name=f"ab-{secret}")
    port = _free_port()
    out_dir = tmp_path / "ab-out"
    html_out = tmp_path / "ab.html"

    code = cli.main(
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--llama-bin",
            str(executable),
            "--llama-port",
            str(port),
            "--llama-gpu-layers",
            "0",
            "--no-llama-slots",
            "--no-llama-cache-prompt",
            "--llama-startup-timeout",
            "5.0",
            "--api-key",
            secret,
            "--html-out",
            str(html_out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert f"model sha256: {expected_sha256}" in captured.out
    assert "prefix cache ab dashboard written to:" in captured.out
    assert secret not in captured.out
    assert secret not in captured.err

    startup_pids = startup_log.read_text(encoding="utf-8").splitlines()
    assert len(startup_pids) == 1
    argv = json.loads(argv_log.read_text(encoding="utf-8"))
    assert "--no-slots" in argv
    assert "--no-cache-prompt" in argv

    ab_path = out_dir / "prefix_cache_ab.json"
    comparison = PrefixCacheComparison.from_dict(json.loads(ab_path.read_text(encoding="utf-8")))
    assert comparison.provenance.runtime == "llama-server"
    assert comparison.provenance.model_sha256 == expected_sha256
    assert comparison.warm_cached_tokens_total == 48
    assert comparison.warm_prompt_tokens_total == 64
    assert comparison.warm_cache_hit_rate == pytest.approx(0.75)
    assert html_out.is_file()
    for artifact in (ab_path, out_dir / "cold_trace.json", out_dir / "warm_trace.json", html_out):
        assert secret not in artifact.read_text(encoding="utf-8")

    with pytest.raises(ProcessLookupError):
        os.kill(int(startup_pids[0]), 0)


def test_managed_llama_cli_and_config_fail_closed_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"ok")
    scenario_path = _write_scenario(tmp_path / "scenario.yaml", name="val")
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="65535"):
        LlamaServerConfig(model_path=model_path, port=70000)
    with pytest.raises(ValueError, match="CR, LF, or NUL"):
        LlamaServerConfig(model_path=model_path, api_key="bad\nkey")
    with pytest.raises(ValueError, match="CR, LF, or NUL"):
        LlamaServerConfig(model_path=model_path, host="127.0.0.1\r")

    secret = "sk-v10-validation-secret"
    monkeypatch.setenv("LLAMA_BAD_KEY", secret)
    cases = [
        [
            "ladder",
            "--scenario",
            str(scenario_path),
            "--concurrencies",
            "1",
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--target",
            "http://127.0.0.1:8080",
        ],
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--profile",
            "local-llama",
        ],
        [
            "ladder",
            "--scenario",
            str(scenario_path),
            "--concurrencies",
            "1",
            "--out-dir",
            str(out_dir),
            "--target",
            "http://127.0.0.1:8080",
            "--llama-port",
            "8099",
        ],
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--out-dir",
            str(out_dir),
            "--target",
            "http://127.0.0.1:8080",
            "--llama-bin",
            "llama-server",
        ],
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--out-dir",
            str(out_dir),
            "--target",
            "http://127.0.0.1:8080",
            "--no-llama-cache-prompt",
        ],
        [
            "ladder",
            "--scenario",
            str(scenario_path),
            "--concurrencies",
            "1",
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(tmp_path / "missing.gguf"),
        ],
        [
            "ladder",
            "--scenario",
            str(scenario_path),
            "--concurrencies",
            "1",
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--llama-port",
            "70000",
            "--api-key-env",
            "LLAMA_BAD_KEY",
        ],
        [
            "prefix-ab",
            "--scenario",
            str(scenario_path),
            "--out-dir",
            str(out_dir),
            "--llama-model",
            str(model_path),
            "--llama-startup-timeout",
            "0",
        ],
    ]
    for argv in cases:
        code = cli.main(argv)
        err = capsys.readouterr().err
        assert code == 1, f"expected exit 1 for {argv}"
        assert "Traceback" not in err
        assert secret not in err
        assert len(err.strip().splitlines()) == 1
