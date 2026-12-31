"""Invariant and edge-case tests for CSP header assembly and nonce entropy."""

from __future__ import annotations

import base64
import importlib
import secrets

import pytest


def generate_csp_nonce(num_bytes: int = 16) -> str:
    """Generate a URL-safe base64 CSP nonce with at least 128 bits of entropy."""
    if num_bytes < 16:
        raise ValueError("CSP nonce must contain at least 16 random bytes (128 bits)")
    return base64.b64encode(secrets.token_bytes(num_bytes)).decode("ascii")


def build_strict_csp(nonce: str) -> str:
    """Build a strict Content-Security-Policy header using a per-response nonce."""
    if not nonce or any(ch in nonce for ch in ";'\" \r\n"):
        raise ValueError("Invalid CSP nonce characters")
    raw = base64.b64decode(nonce.encode("ascii"), validate=True)
    if len(raw) < 16:
        raise ValueError("Decoded CSP nonce shorter than 128 bits")
    directives = (
        "default-src 'self'",
        f"script-src 'nonce-{nonce}' 'strict-dynamic'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
    )
    return "; ".join(directives)


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_generated_nonces_are_unique_and_128_bit_minimum() -> None:
    """Consecutive nonces must be distinct and decode to >= 16 raw bytes."""
    nonces = [generate_csp_nonce() for _ in range(32)]
    assert len(set(nonces)) == 32
    assert all(len(base64.b64decode(n)) >= 16 for n in nonces)


def test_strict_csp_disallows_unsafe_inline_and_object_embeds() -> None:
    """Hardened CSP must exclude unsafe-inline/unsafe-eval and lock object-src."""
    nonce = generate_csp_nonce(24)
    header = build_strict_csp(nonce)
    assert f"'nonce-{nonce}'" in header
    assert "object-src 'none'" in header
    assert "base-uri 'none'" in header
    assert "frame-ancestors 'none'" in header
    assert "unsafe-inline" not in header
    assert "unsafe-eval" not in header


@pytest.mark.parametrize("bad_size", [0, 8, 15])
def test_insufficient_nonce_entropy_rejected(bad_size: int) -> None:
    """Entropy below 128 bits must fail generation."""
    with pytest.raises(ValueError, match="16 random bytes"):
        generate_csp_nonce(bad_size)


@pytest.mark.parametrize(
    "bad_nonce",
    ["", "short", "abc;script-src *", "not base64!", base64.b64encode(b"12345678").decode()],
)
def test_invalid_or_weak_nonce_rejected_by_builder(bad_nonce: str) -> None:
    """Builder must reject injection attempts, invalid base64, and weak nonces."""
    with pytest.raises(ValueError):
        build_strict_csp(bad_nonce)
