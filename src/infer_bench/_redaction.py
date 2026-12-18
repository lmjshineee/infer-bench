"""Shared secret redaction and sensitive-header detection helpers."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from typing import Any

_SENSITIVE_HEADER_EXACT = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
    }
)
_SENSITIVE_HEADER_SUBSTRINGS = (
    "api-key",
    "apikey",
    "token",
    "secret",
    "password",
    "credential",
)


def _normalize_secrets(secrets: str | Sequence[str | None] | None) -> list[str]:
    if secrets is None:
        return []
    if isinstance(secrets, str):
        return [secrets] if secrets else []
    unique = {item for item in secrets if isinstance(item, str) and item}
    return sorted(unique, key=len, reverse=True)


def _secret_variants(secret: str) -> list[str]:
    json_raw = json.dumps(secret, ensure_ascii=False)[1:-1]
    json_ascii = json.dumps(secret, ensure_ascii=True)[1:-1]
    variants = {
        secret,
        json_raw,
        json_ascii,
        html.escape(secret, quote=True),
        html.escape(json_raw, quote=True),
        html.escape(json_ascii, quote=True),
    }
    return sorted((item for item in variants if item), key=len, reverse=True)


def redact_text(text: str, secrets: str | Sequence[str | None] | None) -> str:
    """Redact raw, JSON-escaped, and HTML-escaped forms of any secret from text."""
    normalized = _normalize_secrets(secrets)
    if not normalized or not text:
        return text
    all_variants: set[str] = set()
    for secret in normalized:
        all_variants.update(_secret_variants(secret))
    redacted = text
    for variant in sorted(all_variants, key=len, reverse=True):
        if variant in redacted:
            redacted = redacted.replace(variant, "***")
    return redacted


def redact_value(value: Any, secrets: str | Sequence[str | None] | None) -> Any:
    """Recursively redact secrets inside structured Python JSON-like objects."""
    normalized = _normalize_secrets(secrets)
    if not normalized:
        return value
    if isinstance(value, str):
        return redact_text(value, normalized)
    if isinstance(value, list):
        return [redact_value(item, normalized) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item, normalized) for item in value)
    if isinstance(value, dict):
        return {
            (redact_text(key, normalized) if isinstance(key, str) else key): redact_value(
                item, normalized
            )
            for key, item in value.items()
        }
    return value


def is_sensitive_header_name(name: str) -> bool:
    """Return True if an HTTP header name commonly carries credentials."""
    stripped = name.strip().lower()
    if stripped in _SENSITIVE_HEADER_EXACT:
        return True
    return any(marker in stripped for marker in _SENSITIVE_HEADER_SUBSTRINGS)
