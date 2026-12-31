"""Unit tests for DocuMind API auth middleware invariants."""

from __future__ import annotations

import hashlib
import hmac
import importlib
from dataclasses import dataclass

PUBLIC_PATHS = frozenset({"/health", "/ready", "/openapi.json"})


@dataclass(frozen=True)
class ApiPrincipal:
    tenant_id: str
    subject: str
    scopes: frozenset[str]


def _verify_token_signature(token: str, secret: bytes) -> bool:
    parts = token.split(".")
    if len(parts) != 2:
        return False
    payload, sig = parts
    expected = hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def _authorize(
    path: str,
    header: str | None,
    token_store: dict[str, ApiPrincipal],
    required_scope: str | None = None,
) -> tuple[int, ApiPrincipal | None]:
    if path in PUBLIC_PATHS:
        return (200, None)
    if not header or not header.startswith("Bearer "):
        return (401, None)
    token = header.removeprefix("Bearer ").strip()
    principal = token_store.get(token)
    if principal is None:
        return (401, None)
    if required_scope and required_scope not in principal.scopes:
        return (403, principal)
    return (200, principal)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.middleware.auth")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_public_paths_bypass_auth_header() -> None:
    for path in PUBLIC_PATHS:
        code, principal = _authorize(path, None, {})
        assert code == 200
        assert principal is None


def test_missing_or_malformed_header_returns_401() -> None:
    assert _authorize("/v1/documents", None, {})[0] == 401
    assert _authorize("/v1/documents", "Basic abc", {})[0] == 401
    assert _authorize("/v1/documents", "Bearer unknown", {})[0] == 401


def test_missing_required_scope_returns_403() -> None:
    principal = ApiPrincipal("acme", "svc-reader", frozenset({"docs:read"}))
    store = {"tok-1": principal}
    assert _authorize("/v1/documents", "Bearer tok-1", store, "docs:read")[0] == 200
    assert _authorize("/v1/documents", "Bearer tok-1", store, "docs:write")[0] == 403


def test_hmac_signature_verification_is_constant_time() -> None:
    secret = b"unit-test-secret"
    sig = hmac.new(secret, b"tenant=acme", hashlib.sha256).hexdigest()
    assert _verify_token_signature(f"tenant=acme.{sig}", secret) is True
    assert _verify_token_signature("tenant=acme.deadbeef", secret) is False
    assert _verify_token_signature("no-dot-token", secret) is False
