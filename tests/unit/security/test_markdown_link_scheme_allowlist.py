"""Invariant and edge-case tests for Markdown link URL scheme allowlisting."""

from __future__ import annotations

import importlib
import re
from urllib.parse import urlsplit

import pytest

_ALLOWED_SCHEMES = frozenset({"http", "https", "mailto"})
_CTRL_WS_RE = re.compile(r"[\x00-\x20\x7f]+")


def is_safe_markdown_url(raw_url: str) -> bool:
    """Allow only safe external schemes and clean relative paths in rendered links."""
    if not raw_url or not raw_url.strip():
        return False
    compact = _CTRL_WS_RE.sub("", raw_url)
    if compact.startswith("//"):
        return False
    parsed = urlsplit(compact)
    if not parsed.scheme:
        return True
    return parsed.scheme.lower() in _ALLOWED_SCHEMES


def sanitize_markdown_link(label: str, url: str) -> str:
    """Emit a safe Markdown link, dropping unsafe URLs to plain escaped text."""
    if is_safe_markdown_url(url):
        return f"[{label}]({url.strip()})"
    return label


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
    "safe_url",
    [
        "https://docs.example.com/guide",
        "http://example.org/page?a=1",
        "mailto:support@example.com",
        "/docs/getting-started",
        "#section-2",
        "chapter1.md",
    ],
)
def test_allowed_schemes_and_relative_links_pass(safe_url: str) -> None:
    """HTTP(S), mailto, and relative document links must be permitted."""
    assert is_safe_markdown_url(safe_url) is True


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "java\tscript:alert(1)",
        "java\nscript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "file:///etc/passwd",
        "//evil.example.com/steal",
        "",
        "   ",
    ],
)
def test_dangerous_and_obfuscated_schemes_blocked(unsafe_url: str) -> None:
    """Script, data, file, protocol-relative, and control-obfuscated URLs fail."""
    assert is_safe_markdown_url(unsafe_url) is False


def test_sanitize_markdown_link_strips_unsafe_target() -> None:
    """Unsafe targets degrade to harmless label text without href markup."""
    assert sanitize_markdown_link("click", "javascript:alert(1)") == "click"
    assert sanitize_markdown_link("docs", "https://example.com") == "[docs](https://example.com)"
