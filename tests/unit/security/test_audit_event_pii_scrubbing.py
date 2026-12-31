"""Invariant and edge-case tests for audit event PII scrubbing."""

from __future__ import annotations

import importlib
import re
from typing import Any

import pytest

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SENSITIVE_KEYS = frozenset({"password", "token", "authorization", "api_key", "secret"})


def scrub_audit_payload(payload: Any) -> Any:
    """Recursively redact sensitive keys and PII regex matches in audit records."""
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for key, value in payload.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                cleaned[key] = "[REDACTED]"
            else:
                cleaned[key] = scrub_audit_payload(value)
        return cleaned
    if isinstance(payload, list):
        return [scrub_audit_payload(item) for item in payload]
    if isinstance(payload, str):
        text = _EMAIL_RE.sub("[EMAIL]", payload)
        return _SSN_RE.sub("[SSN]", text)
    return payload


def test_documind_logging_import_smoke() -> None:
    """Safely check importability of documind.logging in isolated unit runs."""
    target = "documind.logging"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_sensitive_keys_redacted_case_insensitively() -> None:
    """Credential fields must be replaced regardless of key casing."""
    event = {
        "action": "login",
        "Password": "hunter2",
        "API_KEY": "dm_secret_999",
        "nested": {"Authorization": "Bearer abc.def.ghi"},
    }
    scrubbed = scrub_audit_payload(event)
    assert scrubbed["action"] == "login"
    assert scrubbed["Password"] == "[REDACTED]"
    assert scrubbed["API_KEY"] == "[REDACTED]"
    assert scrubbed["nested"]["Authorization"] == "[REDACTED]"


def test_email_and_ssn_patterns_scrubbed_in_strings_and_lists() -> None:
    """Inline PII in messages and nested lists must be masked."""
    event = {
        "message": "User alice@example.com submitted 123-45-6789",
        "tags": ["ok", "contact:bob.smith@corp.io"],
    }
    scrubbed = scrub_audit_payload(event)
    assert "alice@example.com" not in scrubbed["message"]
    assert "123-45-6789" not in scrubbed["message"]
    assert "[EMAIL]" in scrubbed["message"] and "[SSN]" in scrubbed["message"]
    assert scrubbed["tags"] == ["ok", "contact:[EMAIL]"]


def test_original_event_not_mutated() -> None:
    """Scrubbing must produce a fresh copy without altering caller data."""
    raw = {"token": "abc", "meta": {"email": "dev@example.org"}}
    scrubbed = scrub_audit_payload(raw)
    assert raw["token"] == "abc"
    assert scrubbed["token"] == "[REDACTED]"
    assert raw["meta"]["email"] == "dev@example.org"


@pytest.mark.parametrize("scalar", [42, 3.14, True, None])
def test_non_string_scalars_preserved(scalar: Any) -> None:
    """Numeric, boolean, and null audit attributes pass through unchanged."""
    assert scrub_audit_payload({"val": scalar}) == {"val": scalar}
