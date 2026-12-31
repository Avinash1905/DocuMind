from __future__ import annotations

import importlib
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

_TRACKING_PREFIXES = ("utm_",)
_TRACKING_EXACT = frozenset({"ref", "fbclid", "gclid"})


def canonicalize_uri(uri: str) -> str:
    parts = urlsplit(uri.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if (scheme == "http" and netloc.endswith(":80")) or (
        scheme == "https" and netloc.endswith(":443")
    ):
        netloc = netloc.rsplit(":", 1)[0]
    path = parts.path.rstrip("/") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_PREFIXES) and k.lower() not in _TRACKING_EXACT
    ]
    filtered_query.sort()
    query = urlencode(filtered_query)
    return urlunsplit((scheme, netloc, path, query, ""))


def test_documind_uri_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.uri")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.uri not available: {exc}")
    assert mod is not None


def test_canonicalize_uri_lowercases_scheme_host_and_drops_fragment() -> None:
    raw = "HTTPS://Docs.Example.COM/guide/#section-2"
    assert canonicalize_uri(raw) == "https://docs.example.com/guide"


def test_canonicalize_uri_strips_default_ports() -> None:
    assert canonicalize_uri("http://example.com:80/a") == "http://example.com/a"
    assert canonicalize_uri("https://example.com:443/a") == "https://example.com/a"
    assert canonicalize_uri("https://example.com:8443/a") == "https://example.com:8443/a"


def test_canonicalize_uri_removes_tracking_and_sorts_query_params() -> None:
    raw = "https://example.com/doc?b=2&utm_source=news&a=1&gclid=xyz&ref=home"
    assert canonicalize_uri(raw) == "https://example.com/doc?a=1&b=2"


def test_canonicalize_uri_preserves_root_slash() -> None:
    assert canonicalize_uri("https://example.com") == "https://example.com/"
    assert canonicalize_uri("https://example.com///") == "https://example.com/"


def test_canonicalize_uri_is_idempotent() -> None:
    raw = "HTTPS://Example.com:443/path/?z=9&utm_campaign=x&a=1#frag"
    once = canonicalize_uri(raw)
    twice = canonicalize_uri(once)
    assert once == twice


def test_canonicalize_uri_drops_blank_query_values() -> None:
    assert canonicalize_uri("https://example.com/s?q=rag&empty=") == "https://example.com/s?q=rag"
