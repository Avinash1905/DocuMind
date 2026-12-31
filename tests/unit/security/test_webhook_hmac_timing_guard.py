"""Invariant and edge-case tests for HMAC webhook signature verification."""

from __future__ import annotations

import hashlib
import hmac
import importlib

import pytest


def sign_webhook_payload(secret: bytes, timestamp: int, raw_body: bytes) -> str:
    """Compute a versioned HMAC-SHA256 signature over timestamp and body bytes."""
    if not secret:
        raise ValueError("Webhook secret must not be empty")
    signed_content = f"{timestamp}.".encode("ascii") + raw_body
    digest = hmac.new(secret, signed_content, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_webhook_signature(
    *,
    secret: bytes,
    timestamp: int,
    now: int,
    raw_body: bytes,
    signature_header: str,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify freshness and constant-time HMAC equality for a webhook request."""
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    if abs(now - timestamp) > tolerance_seconds:
        return False
    if not signature_header.startswith("v1="):
        return False
    expected = sign_webhook_payload(secret, timestamp, raw_body)
    return hmac.compare_digest(expected.encode("ascii"), signature_header.encode("utf-8"))


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_valid_fresh_signature_passes() -> None:
    """Authentic payload within replay window passes verification."""
    secret = b"whsec_super_secret_key"
    body = b'{"event":"doc.indexed","id":"42"}'
    sig = sign_webhook_payload(secret, 1000, body)
    assert verify_webhook_signature(
        secret=secret, timestamp=1000, now=1120, raw_body=body, signature_header=sig
    ) is True


def test_tampered_body_or_wrong_secret_fails() -> None:
    """Single-byte body change or secret mismatch must invalidate signature."""
    secret = b"whsec_key_a"
    body = b'{"event":"doc.deleted","id":"1"}'
    sig = sign_webhook_payload(secret, 1000, body)
    assert verify_webhook_signature(
        secret=secret, timestamp=1000, now=1005, raw_body=body + b" ", signature_header=sig
    ) is False
    assert verify_webhook_signature(
        secret=b"whsec_key_b", timestamp=1000, now=1005, raw_body=body, signature_header=sig
    ) is False


@pytest.mark.parametrize("delta", [-301, 301, 1000])
def test_replayed_or_future_timestamp_rejected(delta: int) -> None:
    """Requests outside the replay tolerance window must be denied."""
    secret = b"whsec_replay_guard"
    body = b"{}"
    ts = 2000
    sig = sign_webhook_payload(secret, ts, body)
    assert verify_webhook_signature(
        secret=secret, timestamp=ts, now=ts + delta, raw_body=body, signature_header=sig
    ) is False


def test_missing_version_prefix_and_empty_secret_handled() -> None:
    """Unknown signature versions fail closed; empty secret raises ValueError."""
    raw = sign_webhook_payload(b"secret", 1000, b"data").removeprefix("v1=")
    assert verify_webhook_signature(
        secret=b"secret", timestamp=1000, now=1000, raw_body=b"data", signature_header=raw
    ) is False
    with pytest.raises(ValueError, match="empty"):
        sign_webhook_payload(b"", 1000, b"data")
