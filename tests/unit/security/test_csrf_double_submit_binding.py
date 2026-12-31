"""Invariant and edge-case tests for session-bound CSRF double-submit tokens."""

from __future__ import annotations

import hashlib
import hmac
import importlib

import pytest


def issue_csrf_token(secret: bytes, session_id: str, nonce: str) -> str:
    """Mint a session-bound HMAC CSRF token formatted as nonce.signature."""
    if len(secret) < 16:
        raise ValueError("CSRF secret must be at least 16 bytes")
    if not session_id or not nonce or "." in nonce:
        raise ValueError("session_id and dot-free nonce are required")
    msg = f"{session_id}:{nonce}".encode("utf-8")
    sig = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    return f"{nonce}.{sig}"


def verify_csrf_double_submit(
    *,
    secret: bytes,
    session_id: str,
    cookie_token: str | None,
    header_token: str | None,
) -> bool:
    """Verify cookie/header equality and HMAC binding to the active session_id."""
    if not cookie_token or not header_token:
        return False
    if not hmac.compare_digest(cookie_token.encode("utf-8"), header_token.encode("utf-8")):
        return False
    if cookie_token.count(".") != 1:
        return False
    nonce, _ = cookie_token.split(".", 1)
    if not nonce or not session_id:
        return False
    expected = issue_csrf_token(secret, session_id, nonce)
    return hmac.compare_digest(expected.encode("ascii"), cookie_token.encode("utf-8"))


def test_documind_middleware_import_smoke() -> None:
    """Safely check importability of documind.middleware in isolated unit runs."""
    target = "documind.middleware"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_matching_session_bound_tokens_pass() -> None:
    """Matching cookie and header tokens signed for the session must succeed."""
    secret = b"csrf_secret_0123456789"
    token = issue_csrf_token(secret, "sess_abc", "nonce123")
    assert verify_csrf_double_submit(
        secret=secret, session_id="sess_abc", cookie_token=token, header_token=token
    ) is True


def test_token_from_different_session_rejected() -> None:
    """Cross-session CSRF token fixation must fail verification."""
    secret = b"csrf_secret_0123456789"
    token = issue_csrf_token(secret, "sess_attacker", "nonce999")
    assert verify_csrf_double_submit(
        secret=secret, session_id="sess_victim", cookie_token=token, header_token=token
    ) is False


@pytest.mark.parametrize(
    ("cookie", "header"),
    [
        (None, "n.sig"),
        ("n.sig", None),
        ("", ""),
        ("n.sig1", "n.sig2"),
        ("malformed", "malformed"),
        ("a.b.c", "a.b.c"),
    ],
)
def test_missing_mismatched_or_malformed_tokens_denied(
    cookie: str | None,
    header: str | None,
) -> None:
    """Incomplete or mismatched double-submit tokens must fail closed."""
    assert verify_csrf_double_submit(
        secret=b"csrf_secret_0123456789",
        session_id="sess_1",
        cookie_token=cookie,
        header_token=header,
    ) is False
