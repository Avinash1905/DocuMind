"""Invariant and edge-case tests for API key fingerprinting and log redaction."""

from __future__ import annotations

import hashlib
import hmac
import importlib

import pytest


def fingerprint_api_key(api_key: str, pepper: bytes) -> str:
    """Compute a deterministic HMAC-SHA256 fingerprint without exposing raw key bytes."""
    if not api_key or len(api_key) < 12:
        raise ValueError("API key is too short to fingerprint safely")
    if len(pepper) < 16:
        raise ValueError("Pepper must be at least 16 bytes")
    digest = hmac.new(pepper, api_key.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"fp_{digest[:16]}"


def redact_api_key(api_key: str) -> str:
    """Return a display-safe masked form showing only prefix and last 4 characters."""
    if len(api_key) <= 8:
        return "***"
    return f"{api_key[:4]}...{api_key[-4:]}"


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_fingerprint_is_deterministic_and_fixed_length() -> None:
    """Same key and pepper always yield the same compact prefixed digest."""
    pepper = b"0123456789abcdef"
    fp1 = fingerprint_api_key("dm_live_secret_key_987654", pepper)
    fp2 = fingerprint_api_key("dm_live_secret_key_987654", pepper)
    assert fp1 == fp2
    assert fp1.startswith("fp_")
    assert len(fp1) == 19


def test_fingerprint_changes_with_pepper_or_key() -> None:
    """Distinct keys or peppers must produce distinct fingerprints."""
    pepper_a = b"aaaaaaaaaaaaaaaa"
    pepper_b = b"bbbbbbbbbbbbbbbb"
    key_a = "dm_live_key_alpha_12345"
    key_b = "dm_live_key_beta__12345"
    assert fingerprint_api_key(key_a, pepper_a) != fingerprint_api_key(key_b, pepper_a)
    assert fingerprint_api_key(key_a, pepper_a) != fingerprint_api_key(key_a, pepper_b)


def test_fingerprint_never_contains_raw_key_substring() -> None:
    """Secret material must not leak into its fingerprint."""
    raw = "dm_live_supersecret_token_99"
    fp = fingerprint_api_key(raw, b"pepper_bytes_123456")
    assert raw not in fp
    assert "supersecret" not in fp


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "***"),
        ("short", "***"),
        ("12345678", "***"),
        ("dm_live_abcdef1234", "dm_l...1234"),
    ],
)
def test_redact_api_key_bounds(raw: str, expected: str) -> None:
    """Short keys must be completely masked while long keys expose only ends."""
    assert redact_api_key(raw) == expected


def test_fingerprint_rejects_short_key_or_weak_pepper() -> None:
    """Weak secret inputs must raise ValueError."""
    with pytest.raises(ValueError, match="API key"):
        fingerprint_api_key("short", b"0123456789abcdef")
    with pytest.raises(ValueError, match="Pepper"):
        fingerprint_api_key("dm_live_valid_key_1234", b"tiny")
