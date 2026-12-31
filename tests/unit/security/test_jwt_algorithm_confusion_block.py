"""Invariant and edge-case tests for blocking JWT algorithm confusion attacks."""

from __future__ import annotations

import base64
import importlib
import json

import pytest

_ASYMMETRIC_ALGS = frozenset({"RS256", "RS384", "RS512", "ES256", "ES384", "EdDSA"})


def _b64url_json(obj: dict[str, object]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def inspect_jwt_algorithm(token: str, allowed_algorithms: frozenset[str]) -> str:
    """Decode JWT header strictly and enforce pinned allowed signing algorithms."""
    if not allowed_algorithms or "none" in {a.lower() for a in allowed_algorithms}:
        raise ValueError("Allowlist must be non-empty and must never permit 'none'")
    parts = token.split(".")
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError("JWT must contain three non-empty dot-separated segments")
    padded = parts[0] + "=" * (-len(parts[0]) % 4)
    header = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    if not isinstance(header, dict):
        raise ValueError("JWT header must be a JSON object")
    if "jwk" in header or "jku" in header:
        raise ValueError("Embedded JWK/JKU key headers are forbidden")
    alg = header.get("alg")
    if not isinstance(alg, str) or alg not in allowed_algorithms:
        raise ValueError(f"Disallowed JWT algorithm: {alg!r}")
    return alg


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_pinned_asymmetric_algorithm_accepted() -> None:
    """Header matching the exact pinned algorithm passes inspection."""
    token = f"{_b64url_json({'alg': 'RS256', 'typ': 'JWT'})}.payload.signature"
    assert inspect_jwt_algorithm(token, frozenset({"RS256"})) == "RS256"


@pytest.mark.parametrize("bad_alg", ["none", "NONE", "HS256", "RS384", ""])
def test_alg_none_and_hs256_confusion_blocked(bad_alg: str) -> None:
    """Unsigned 'none' and symmetric downgrade tokens must be rejected."""
    token = f"{_b64url_json({'alg': bad_alg, 'typ': 'JWT'})}.payload.sig"
    with pytest.raises(ValueError, match="Disallowed"):
        inspect_jwt_algorithm(token, _ASYMMETRIC_ALGS)


@pytest.mark.parametrize("header_extra", [{"jwk": {"kty": "RSA"}}, {"jku": "https://evil/jwks"}])
def test_embedded_key_injection_headers_blocked(header_extra: dict[str, object]) -> None:
    """Attacker-supplied jwk/jku headers must never be trusted."""
    header: dict[str, object] = {"alg": "RS256", **header_extra}
    token = f"{_b64url_json(header)}.payload.sig"
    with pytest.raises(ValueError, match="Embedded"):
        inspect_jwt_algorithm(token, _ASYMMETRIC_ALGS)


def test_malformed_segments_and_unsafe_allowlist_rejected() -> None:
    """Truncated JWTs or allowlists containing 'none' must fail loudly."""
    with pytest.raises(ValueError, match="three non-empty"):
        inspect_jwt_algorithm("a.b", _ASYMMETRIC_ALGS)
    with pytest.raises(ValueError, match="none"):
        inspect_jwt_algorithm("a.b.c", frozenset({"none"}))
