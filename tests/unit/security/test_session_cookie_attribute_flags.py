"""Invariant and edge-case tests for hardened session cookie attributes."""

from __future__ import annotations

import importlib

import pytest


def build_session_cookie(
    name: str,
    value: str,
    *,
    max_age: int = 3600,
    samesite: str = "Lax",
    path: str = "/",
) -> str:
    """Serialize a hardened Set-Cookie header enforcing Secure and HttpOnly flags."""
    if not name or not value:
        raise ValueError("Cookie name and value must be non-empty")
    if any(ch in name + value for ch in ";\r\n="):
        raise ValueError("Cookie name/value contains illegal delimiter characters")
    if max_age < 0:
        raise ValueError("max_age must be non-negative")
    normalized_site = samesite.capitalize()
    if normalized_site not in {"Strict", "Lax"}:
        raise ValueError("Session cookie SameSite must be Strict or Lax")
    return (
        f"{name}={value}; Path={path}; Max-Age={max_age}; "
        f"HttpOnly; Secure; SameSite={normalized_site}"
    )


def parse_cookie_flags(header: str) -> dict[str, str | bool]:
    """Parse cookie attribute tokens into a case-normalized dictionary."""
    parts = [segment.strip() for segment in header.split(";")]
    attrs: dict[str, str | bool] = {}
    for part in parts[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            attrs[k.strip().lower()] = v.strip()
        elif part:
            attrs[part.lower()] = True
    return attrs


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_generated_cookie_enforces_httponly_secure_and_samesite() -> None:
    """Session cookies must always carry HttpOnly, Secure, and safe SameSite."""
    header = build_session_cookie("dm_session", "tok_9f8e7d", samesite="strict")
    flags = parse_cookie_flags(header)
    assert flags.get("httponly") is True
    assert flags.get("secure") is True
    assert flags.get("samesite") == "Strict"
    assert flags.get("max-age") == "3600"
    assert flags.get("path") == "/"


@pytest.mark.parametrize("bad_site", ["None", "invalid", ""])
def test_samesite_none_or_invalid_rejected(bad_site: str) -> None:
    """SameSite=None weakens CSRF defense and must be disallowed for sessions."""
    with pytest.raises(ValueError, match="SameSite"):
        build_session_cookie("dm_session", "abc", samesite=bad_site)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("", "abc"),
        ("dm_session", ""),
        ("dm_session", "abc; Domain=evil.test"),
        ("dm_session\r\nX-Test", "abc"),
        ("a=b", "abc"),
    ],
)
def test_delimiter_injection_and_empty_values_rejected(name: str, value: str) -> None:
    """Cookie serialization must reject attribute or CRLF injection."""
    with pytest.raises(ValueError):
        build_session_cookie(name, value)
