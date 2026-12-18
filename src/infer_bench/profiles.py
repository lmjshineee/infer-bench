"""Local named target profile store with 0600 file permissions and secret redaction."""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from infer_bench._redaction import is_sensitive_header_name

PROFILES_ENV_VAR = "INFER_BENCH_PROFILES_PATH"
DEFAULT_PROFILES_PATH = Path.home() / ".config" / "infer-bench" / "profiles.yaml"

_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_ALLOWED_PROFILE_FIELDS = frozenset({"target", "api_key", "api_key_env", "extra_headers"})


def _validate_profile_name(name: str) -> str:
    if not isinstance(name, str) or not _PROFILE_NAME_RE.match(name):
        raise ValueError(
            f"invalid profile name {name!r}; expected 1-64 chars matching "
            "[A-Za-z0-9][A-Za-z0-9._-]*"
        )
    return name


def _validate_target_url(target: str) -> str:
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"profile target must be a non-empty URL, got {target!r}")
    cleaned = target.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"profile target must be an http(s) URL, got {target!r}")
    return cleaned


def _validate_env_var_name(var_name: str) -> str:
    if not isinstance(var_name, str) or not _ENV_NAME_RE.match(var_name):
        raise ValueError(f"invalid environment variable name {var_name!r}")
    return var_name


def _validate_headers(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"extra_headers must be a mapping, got {raw!r}")
    validated: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"extra_headers key must be a non-empty string, got {key!r}")
        if not isinstance(value, str):
            raise ValueError(f"extra_headers[{key!r}] must be a string, got {value!r}")
        if "\r" in key or "\n" in key or "\r" in value or "\n" in value:
            raise ValueError("extra_headers must not contain CR or LF characters")
        validated[key.strip()] = value
    return validated


@dataclass(slots=True)
class TargetProfile:
    """Named connection profile binding a target URL, optional auth, and headers."""

    name: str
    target: str
    api_key: str | None = None
    api_key_env: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = _validate_profile_name(self.name)
        self.target = _validate_target_url(self.target)
        if self.api_key is not None:
            if not isinstance(self.api_key, str) or not self.api_key:
                raise ValueError("profile api_key must be a non-empty string or None")
            if "\r" in self.api_key or "\n" in self.api_key:
                raise ValueError("profile api_key must not contain CR or LF characters")
        if self.api_key_env is not None:
            self.api_key_env = _validate_env_var_name(self.api_key_env)
        if self.api_key is not None and self.api_key_env is not None:
            raise ValueError("profile cannot set both api_key and api_key_env")
        self.extra_headers = _validate_headers(self.extra_headers)

    def auth_summary(self) -> str:
        """Return a safe redacted summary of authentication configuration."""
        if self.api_key is not None:
            return "saved (***)"
        if self.api_key_env is not None:
            return f"env:{self.api_key_env}"
        return "none"

    def to_storage_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"target": self.target}
        if self.api_key is not None:
            payload["api_key"] = self.api_key
        if self.api_key_env is not None:
            payload["api_key_env"] = self.api_key_env
        if self.extra_headers:
            payload["extra_headers"] = dict(self.extra_headers)
        return payload

    def to_public_dict(self) -> dict[str, Any]:
        """Return a secret-free dictionary safe for printing or JSON display."""
        safe_headers = {
            key: ("***" if is_sensitive_header_name(key) else value)
            for key, value in self.extra_headers.items()
        }
        return {
            "name": self.name,
            "target": self.target,
            "auth": self.auth_summary(),
            "extra_headers": safe_headers,
        }


def resolve_profiles_path(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the local profiles YAML path (defaults to ~/.config/infer-bench/profiles.yaml)."""
    if path is not None:
        return Path(path).expanduser()
    environ = os.environ if env is None else env
    override = environ.get(PROFILES_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_PROFILES_PATH


def load_profiles(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, TargetProfile]:
    """Load and validate all named profiles from disk; returns empty dict if file is absent."""
    profiles_path = resolve_profiles_path(path, env=env)
    if profiles_path.is_symlink():
        raise ValueError(f"profiles file must not be a symlink: {profiles_path}")
    if not profiles_path.exists():
        return {}
    try:
        raw = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid profiles YAML in {profiles_path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"profiles file must contain a YAML mapping: {profiles_path}")

    profiles: dict[str, TargetProfile] = {}
    for raw_name, entry in raw.items():
        if not isinstance(raw_name, str):
            raise ValueError(f"profile name must be a string, got {raw_name!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"profile {raw_name!r} must be a mapping")
        unknown = sorted(str(key) for key in entry if key not in _ALLOWED_PROFILE_FIELDS)
        if unknown:
            raise ValueError(
                f"profile {raw_name!r} has unknown field(s): {', '.join(unknown)}"
            )
        if "target" not in entry:
            raise ValueError(f"profile {raw_name!r} is missing required field 'target'")
        extra_headers_raw = entry.get("extra_headers")
        profiles[raw_name] = TargetProfile(
            name=raw_name,
            target=entry["target"],
            api_key=entry.get("api_key"),
            api_key_env=entry.get("api_key_env"),
            extra_headers={} if extra_headers_raw is None else extra_headers_raw,
        )
    return profiles


def _write_profiles_file(profiles: Mapping[str, TargetProfile], profiles_path: Path) -> Path:
    if profiles_path.is_symlink():
        raise ValueError(f"profiles file must not be a symlink: {profiles_path}")
    parent_existed = profiles_path.parent.exists()
    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        try:
            os.chmod(profiles_path.parent, 0o700)
        except OSError:
            pass

    serialized = yaml.safe_dump(
        {name: profiles[name].to_storage_dict() for name in sorted(profiles)},
        sort_keys=False,
        allow_unicode=True,
    )
    tmp_path = profiles_path.parent / f".{profiles_path.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, profiles_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return profiles_path


def get_profile(
    name: str,
    *,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> TargetProfile:
    """Return a single validated TargetProfile or raise ValueError if absent."""
    _validate_profile_name(name)
    profiles = load_profiles(path, env=env)
    if name not in profiles:
        available = ", ".join(sorted(profiles)) or "none"
        raise ValueError(f"profile {name!r} not found (available: {available})")
    return profiles[name]


def save_profile(
    profile: TargetProfile,
    *,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Insert or update one profile on disk with 0600 permissions."""
    profiles_path = resolve_profiles_path(path, env=env)
    profiles = load_profiles(profiles_path)
    profiles[profile.name] = profile
    return _write_profiles_file(profiles, profiles_path)


def delete_profile(
    name: str,
    *,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Delete one named profile from disk; returns True if deleted, False if missing."""
    _validate_profile_name(name)
    profiles_path = resolve_profiles_path(path, env=env)
    profiles = load_profiles(profiles_path)
    if name not in profiles:
        return False
    del profiles[name]
    _write_profiles_file(profiles, profiles_path)
    return True


def resolve_env_api_key(
    var_name: str,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Read an API key from an explicit environment variable (fail-closed if unset/empty)."""
    cleaned = _validate_env_var_name(var_name)
    environ = os.environ if env is None else env
    value = environ.get(cleaned)
    if value is None or not value.strip():
        raise ValueError(f"environment variable {cleaned!r} is not set or empty")
    if "\r" in value or "\n" in value:
        raise ValueError(f"environment variable {cleaned!r} must not contain CR or LF characters")
    return value


def resolve_connection(
    *,
    target: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    profile_name: str | None = None,
    require_target: bool = True,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, dict[str, str]]:
    """Resolve effective (target_url, api_key, extra_headers) from CLI flags and optional profile.

    Precedence:
    - ``target``: explicit CLI ``--target`` overrides profile ``target``.
    - ``api_key``: explicit CLI ``--api-key`` / ``--api-key-env`` overrides profile auth; passing
      both ``--api-key`` and ``--api-key-env`` is rejected fail-closed.
    - ``extra_headers``: copied from the selected profile (never leaked across unrelated targets).
    """
    if api_key is not None and api_key_env is not None:
        raise ValueError("cannot specify both --api-key and --api-key-env")

    profile = (
        get_profile(profile_name, path=path, env=env) if profile_name is not None else None
    )

    effective_target = target if target is not None else (profile.target if profile else None)
    if require_target and not effective_target:
        raise ValueError("missing target URL: pass --target or --profile")

    effective_api_key: str | None
    if api_key is not None:
        effective_api_key = api_key
    elif api_key_env is not None:
        effective_api_key = resolve_env_api_key(api_key_env, env=env)
    elif profile is not None:
        if profile.api_key is not None:
            effective_api_key = profile.api_key
        elif profile.api_key_env is not None:
            effective_api_key = resolve_env_api_key(profile.api_key_env, env=env)
        else:
            effective_api_key = None
    else:
        effective_api_key = None

    effective_headers = dict(profile.extra_headers) if profile is not None else {}
    return effective_target, effective_api_key, effective_headers
