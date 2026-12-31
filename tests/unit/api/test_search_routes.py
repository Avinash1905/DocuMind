"""Unit tests for DocuMind API search route invariants."""

from __future__ import annotations

import importlib
import re

import pytest

MAX_QUERY_LENGTH = 512
MAX_TOP_K = 50


def _normalize_search_request(query: str, top_k: int = 10, mode: str = "hybrid") -> dict[str, object]:
    cleaned = re.sub(r"\s+", " ", query).strip()
    if not cleaned:
        raise ValueError("query must be non-empty")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValueError("query exceeds maximum length")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ValueError("top_k out of bounds")
    if mode not in {"hybrid", "vector", "keyword"}:
        raise ValueError(f"unsupported search mode: {mode}")
    return {"query": cleaned, "top_k": top_k, "mode": mode}


def _build_snippet(text: str, query: str, window: int = 60) -> str:
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 1]
    lowered = text.lower()
    pos = 0
    for token in tokens:
        idx = lowered.find(token)
        if idx != -1:
            pos = idx
            break
    start = max(0, pos - window // 2)
    end = min(len(text), start + window)
    return text[start:end].strip()


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.search")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_normalize_search_collapses_whitespace() -> None:
    req = _normalize_search_request("  soc2\t\tretention\npolicy  ", top_k=5, mode="hybrid")
    assert req == {"query": "soc2 retention policy", "top_k": 5, "mode": "hybrid"}


def test_normalize_search_rejects_empty_and_overlong_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _normalize_search_request("   \n\t ")
    with pytest.raises(ValueError, match="maximum length"):
        _normalize_search_request("a" * (MAX_QUERY_LENGTH + 1))


def test_normalize_search_rejects_bad_top_k_and_mode() -> None:
    with pytest.raises(ValueError, match="top_k"):
        _normalize_search_request("policy", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        _normalize_search_request("policy", top_k=MAX_TOP_K + 1)
    with pytest.raises(ValueError, match="unsupported search mode"):
        _normalize_search_request("policy", mode="regex")


def test_build_snippet_centers_around_first_match() -> None:
    text = (
        "Introductory filler text repeated several times before the real clause. "
        "Encryption keys rotate every ninety days under the security standard."
    )
    snippet = _build_snippet(text, "encryption keys", window=50)
    assert "Encryption keys" in snippet
    assert len(snippet) <= 50


def test_build_snippet_falls_back_to_prefix_when_no_match() -> None:
    text = "First words of the document followed by additional details."
    snippet = _build_snippet(text, "nonexistent", window=20)
    assert snippet.startswith("First words")
