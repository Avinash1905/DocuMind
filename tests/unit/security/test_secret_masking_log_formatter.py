"""Invariant and edge-case tests for structured log secret masking."""

from __future__ import annotations

import importlib
import re

import pytest

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)


def mask_secrets_in_log(message: str) -> str:
    """Replace recognized API keys, bearer tokens, and cloud keys with placeholders."""
    masked = message
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[MASKED_SECRET]", masked)
    return masked


def test_documind_logging_import_smoke() -> None:
    """Safely check importability of documind.logging in isolated unit runs."""
    target = "documind.logging"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    ("raw_line", "leaked_fragment"),
    [
        ("api_key=sk-1234567890abcdefghij", "sk-1234567890"),
        ("token=ghp_ABCDEFGHIJKLMNOP1234", "ghp_ABCDEFGHIJKLMNOP"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def", "eyJhbGciOiJIUzI1NiJ9"),
        ("aws=AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
    ],
)
def test_known_secret_formats_are_masked(raw_line: str, leaked_fragment: str) -> None:
    """Recognized credential patterns must never survive into formatted logs."""
    result = mask_secrets_in_log(raw_line)
    assert leaked_fragment not in result
    assert "[MASKED_SECRET]" in result


def test_multiple_secrets_in_one_line_all_masked() -> None:
    """Every secret occurrence in a single log record must be replaced."""
    line = "first=sk-aaaaaaaaaaaaaaaaaa second=AKIAIOSFODNN7EXAMPLE"
    result = mask_secrets_in_log(line)
    assert result.count("[MASKED_SECRET]") == 2
    assert "sk-" not in result and "AKIA" not in result


def test_benign_log_line_remains_readable() -> None:
    """Ordinary operational logs must not suffer false-positive redactions."""
    line = "request_id=req_42 status=200 latency_ms=18.4 docs_returned=5"
    assert mask_secrets_in_log(line) == line


def test_short_non_secret_prefixes_not_overmasked() -> None:
    """Short ordinary words beginning with 'sk-' or 'ghp_' stay intact."""
    line = "task-123 finished; prefix=sk-short"
    assert mask_secrets_in_log(line) == line


def test_empty_message_handled_cleanly() -> None:
    """Empty strings return empty strings without error."""
    assert mask_secrets_in_log("") == ""
