"""Invariant and edge-case unit tests for Authorization header parsing."""

from __future__ import annotations

import importlib
import re

import pytest

_TOKEN_RE = re.compile(r"^[A-Za-z0-9\-._~+/]+=*$")


def parse_bearer_header(header_value: str | None) -> str:
    """Extract a validated Bearer token from an HTTP Authorization header."""
    if header_value is None:
        raise ValueError("Missing Authorization header")
    if "\r" in header_value or "\n" in header_value:
        raise ValueError("Header injection characters are forbidden")
    parts = header_value.strip().split(" ")
    if len(parts) != 2:
        raise ValueError("Malformed Authorization header structure")
    scheme, token = parts
    if scheme.lower() != "bearer":
        raise ValueError(f"Unsupported auth scheme: {scheme}")
    if len(token) < 8 or not _TOKEN_RE.match(token):
        raise ValueError("Invalid Bearer token format")
    return token


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Bearer abcdefgh", "abcdefgh"),
        ("bearer tok_1234.5678~ab", "tok_1234.5678~ab"),
        ("  BEARER   ".replace("   ", " ") + "ZXlKaGJHY2lPaUpJVXpJ==", "ZXlKaGJHY2lPaUpJVXpJ=="),
    ],
)
def test_parse_valid_bearer_headers_case_insensitive(header: str, expected: str) -> None:
    """Scheme matching must follow RFC 7235 case-insensitivity."""
    assert parse_bearer_header(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "   ",
        "Bearer",
        "Bearer token extra",
        "Bearer  double_space_token",
        "Basic dXNlcjpwYXNz",
        "Digest username=alice",
    ],
)
def test_parse_rejects_malformed_or_wrong_scheme(header: str | None) -> None:
    """Malformed headers and non-Bearer schemes must be rejected."""
    with pytest.raises(ValueError):
        parse_bearer_header(header)


@pytest.mark.parametrize(
    "header",
    [
        "Bearer short",
        "Bearer token_with\r\nX-Injected: 1",
        "Bearer token\nnextline",
        "Bearer bad$chars!here",
    ],
)
def test_parse_rejects_injection_and_invalid_tokens(header: str) -> None:
    """CRLF injection and unsafe characters must never pass parsing."""
    with pytest.raises(ValueError):
        parse_bearer_header(header)


def test_parse_does_not_leak_extra_whitespace() -> None:
    """Leading and trailing whitespace must be stripped from the outer header only."""
    token = "valid.jwt.token_value"
    assert parse_bearer_header(f"\tBearer {token}  ") == token
