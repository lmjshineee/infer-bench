"""Unit and CLI tests for saved local target profiles and --profile / --api-key-env."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from infer_bench import cli
from infer_bench.profiles import (
    PROFILES_ENV_VAR,
    TargetProfile,
    delete_profile,
    get_profile,
    load_profiles,
    resolve_connection,
    save_profile,
)


def test_profile_store_roundtrip_permissions_and_validation(tmp_path: Path) -> None:
    store_path = tmp_path / "cfg" / "profiles.yaml"
    secret = "oc_sk_unit_test_secret_12345"

    prof = TargetProfile(
        name="opencode-go",
        target="https://opencode.ai/zen/go/v1",
        api_key=secret,
        extra_headers={"x-opencode-session": "ses_demo"},
    )
    saved = save_profile(prof, path=store_path)
    assert saved == store_path
    mode = stat.S_IMODE(os.stat(store_path).st_mode)
    assert mode == 0o600

    loaded = load_profiles(store_path)
    assert list(loaded) == ["opencode-go"]
    fetched = get_profile("opencode-go", path=store_path)
    assert fetched.target == "https://opencode.ai/zen/go/v1"
    assert fetched.api_key == secret
    assert fetched.extra_headers == {"x-opencode-session": "ses_demo"}

    # Public dict never leaks raw api_key.
    pub = fetched.to_public_dict()
    assert secret not in json.dumps(pub)
    assert pub["auth"] == "saved (***)"

    assert delete_profile("opencode-go", path=store_path) is True
    assert delete_profile("opencode-go", path=store_path) is False
    assert load_profiles(store_path) == {}

    # Validation checks.
    with pytest.raises(ValueError):
        TargetProfile(name="../bad", target="https://example.com")
    with pytest.raises(ValueError):
        TargetProfile(name="ok", target="ftp://example.com")
    with pytest.raises(ValueError):
        TargetProfile(
            name="both",
            target="https://example.com",
            api_key="k",
            api_key_env="MY_KEY",
        )
    with pytest.raises(ValueError):
        TargetProfile(
            name="crlf",
            target="https://example.com",
            extra_headers={"X-Bad": "a\nb"},
        )


def test_resolve_connection_precedence_env_and_host_isolation(tmp_path: Path) -> None:
    store_path = tmp_path / "profiles.yaml"
    save_profile(
        TargetProfile(
            name="cloud",
            target="https://opencode.ai/zen/go/v1",
            api_key="sk-from-profile",
            extra_headers={"x-opencode-session": "ses_1"},
        ),
        path=store_path,
    )
    save_profile(
        TargetProfile(
            name="env-cloud",
            target="https://api.example.com/v1",
            api_key_env="CUSTOM_API_KEY",
        ),
        path=store_path,
    )

    # Host isolation: without --profile, saved key is NEVER sent to an unrelated target.
    target, key, headers = resolve_connection(
        target="http://127.0.0.1:8080",
        path=store_path,
        env={},
    )
    assert target == "http://127.0.0.1:8080"
    assert key is None
    assert headers == {}

    # Using --profile pulls target, key, and extra_headers.
    target, key, headers = resolve_connection(profile_name="cloud", path=store_path, env={})
    assert target == "https://opencode.ai/zen/go/v1"
    assert key == "sk-from-profile"
    assert headers == {"x-opencode-session": "ses_1"}

    # Explicit CLI overrides win over profile values.
    target, key, headers = resolve_connection(
        target="https://override.example/v1",
        api_key="sk-cli-override",
        profile_name="cloud",
        path=store_path,
        env={},
    )
    assert target == "https://override.example/v1"
    assert key == "sk-cli-override"

    # Profile referencing api_key_env resolves from env and fails closed if missing.
    target, key, _ = resolve_connection(
        profile_name="env-cloud",
        path=store_path,
        env={"CUSTOM_API_KEY": "sk-from-env"},
    )
    assert key == "sk-from-env"
    with pytest.raises(ValueError, match="CUSTOM_API_KEY"):
        resolve_connection(profile_name="env-cloud", path=store_path, env={})

    # Passing both --api-key and --api-key-env fails closed.
    with pytest.raises(ValueError, match="cannot specify both"):
        resolve_connection(
            target="https://example.com",
            api_key="a",
            api_key_env="B",
            path=store_path,
        )


def test_cli_profile_lifecycle_and_probe_run_with_saved_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_path = tmp_path / "profiles.yaml"
    monkeypatch.setenv(PROFILES_ENV_VAR, str(store_path))
    secret = "oc_sk_live_profile_secret_987"
    captured_headers: list[dict[str, str]] = []

    async def _start_server() -> tuple[web.AppRunner, str]:
        async def handle_models(request: web.Request) -> web.Response:
            captured_headers.append(dict(request.headers))
            if request.headers.get("Authorization") != f"Bearer {secret}":
                return web.json_response({"error": "unauthorized"}, status=401)
            return web.json_response({"object": "list", "data": [{"id": "deepseek-v4.1-flash"}]})

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            captured_headers.append(dict(request.headers))
            if request.headers.get("Authorization") != f"Bearer {secret}":
                return web.json_response({"error": "unauthorized"}, status=401)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            frames: list[dict[str, Any]] = [
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {"content": " world"}}]},
                {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 2}},
            ]
            for frame in frames:
                await resp.write(f"data: {json.dumps(frame)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/zen/go/v1/models", handle_models)
        app.router.add_post("/zen/go/v1/chat/completions", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        return runner, f"http://127.0.0.1:{port}/zen/go/v1"

    loop = asyncio.new_event_loop()
    runner, target_url = loop.run_until_complete(_start_server())
    try:
        # 1. Interactive getpass profile set (never prints secret).
        monkeypatch.setattr(cli.getpass, "getpass", lambda _prompt: secret)
        code = cli.main(
            [
                "profile",
                "set",
                "opencode-go",
                "--target",
                target_url,
                "--header",
                "x-opencode-session: ses_saved_01",
            ]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert secret not in out
        assert "0600" in out

        # 2. profile list (--json and text) never leaks secret.
        code_list = cli.main(["profile", "list", "--json"])
        out_list = capsys.readouterr().out
        assert code_list == 0
        assert secret not in out_list
        listed = json.loads(out_list)
        assert listed[0]["name"] == "opencode-go"
        assert listed[0]["auth"] == "saved (***)"

        # 3. probe --profile opencode-go (no --target or --api-key needed!).
        with ThreadPoolExecutor(max_workers=1) as pool:
            code_probe = loop.run_until_complete(
                loop.run_in_executor(
                    pool,
                    cli.main,
                    ["probe", "--profile", "opencode-go", "--json"],
                )
            )
            out_probe = capsys.readouterr().out
            assert code_probe == 0
            assert secret not in out_probe
            info = json.loads(out_probe)
            assert info["models"] == ["deepseek-v4.1-flash"]
            assert captured_headers[-1].get("x-opencode-session") == "ses_saved_01"

            # 4. run --profile opencode-go (standard engine path also handles /v1 + profile headers)
            scen_path = tmp_path / "scen.yaml"
            scen_path.write_text(
                "\n".join(
                    [
                        "name: profile-smoke",
                        "model: deepseek-v4.1-flash",
                        "num_requests: 2",
                        "max_concurrency: 1",
                        "max_tokens: 16",
                        "timeout_s: 5.0",
                        "include_usage: true",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            report_path = tmp_path / "report.json"
            code_run = loop.run_until_complete(
                loop.run_in_executor(
                    pool,
                    cli.main,
                    [
                        "run",
                        "--profile",
                        "opencode-go",
                        "--scenario",
                        str(scen_path),
                        "--out",
                        str(report_path),
                    ],
                )
            )
            out_run = capsys.readouterr().out
            assert code_run == 0
            assert secret not in out_run
            assert secret not in report_path.read_text(encoding="utf-8")
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            assert report_data["completed_requests"] == 2
            assert captured_headers[-1].get("x-opencode-session") == "ses_saved_01"

        # 5. profile delete works and missing delete returns 1.
        assert cli.main(["profile", "delete", "opencode-go"]) == 0
        capsys.readouterr()
        assert cli.main(["profile", "delete", "opencode-go"]) == 1
        capsys.readouterr()
    finally:
        loop.run_until_complete(runner.cleanup())
        loop.close()
