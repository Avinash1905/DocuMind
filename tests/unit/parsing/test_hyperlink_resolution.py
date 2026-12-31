"""Unit tests for document hyperlink resolution and safe scheme filtering."""

from __future__ import annotations

import importlib
from urllib.parse import urljoin, urlsplit, urlunsplit

import pytest

_ALLOWED_SCHEMES = frozenset({"http", "https"})


def resolve_safe_link(base_url: str, href: str, keep_fragment: bool = True) -> str | None:
    raw = href.strip()
    if not raw:
        return None
    joined = urljoin(base_url, raw)
    parts = urlsplit(joined)
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES or not parts.netloc:
        return None
    fragment = parts.fragment if keep_fragment else ""
    return urlunsplit((scheme, parts.netloc.lower(), parts.path, parts.query, fragment))


def test_documind_links_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.links")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.links not installed in this environment")
    assert mod.__name__ == "documind.parsing.links"


def test_relative_links_resolve_against_base_url() -> None:
    base = "https://docs.example.com/guide/intro.html"
    assert resolve_safe_link(base, "parsing.html") == "https://docs.example.com/guide/parsing.html"
    assert resolve_safe_link(base, "../api/ref#top") == "https://docs.example.com/api/ref#top"
    assert resolve_safe_link(base, "/root") == "https://docs.example.com/root"


def test_fragment_stripping_option() -> None:
    base = "https://example.com/doc"
    assert resolve_safe_link(base, "page#section-2", keep_fragment=False) == "https://example.com/page"
    assert resolve_safe_link(base, "page#section-2", keep_fragment=True) == "https://example.com/page#section-2"


@pytest.mark.parametrize(
    "href",
    ["javascript:alert(1)", "mailto:a@b.com", "data:text/html,hi", "ftp://files.example.com/a", "   "],
)
def test_unsafe_or_non_http_schemes_are_rejected(href: str) -> None:
    assert resolve_safe_link("https://example.com/base/", href) is None


def test_scheme_and_host_are_lowercased_while_path_case_preserved() -> None:
    resolved = resolve_safe_link("https://example.com/", "HTTPS://DOCS.Example.COM/CasePath?Q=1")
    assert resolved == "https://docs.example.com/CasePath?Q=1"
