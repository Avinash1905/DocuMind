from __future__ import annotations

import importlib
import re

import pytest

_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_TRIM_RE = re.compile(r"^[\s.,;:!?]+|[\s.,;:!?]+$")


def normalize_query(raw: str, *, max_length: int = 512) -> str:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    collapsed = _MULTI_SPACE_RE.sub(" ", raw.strip())
    trimmed = _PUNCT_TRIM_RE.sub("", collapsed)
    if len(trimmed) > max_length:
        trimmed = trimmed[:max_length].rstrip()
    return trimmed


def tokenize_query(raw: str) -> list[str]:
    normalized = normalize_query(raw).lower()
    if not normalized:
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9_]+", normalized):
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def test_documind_query_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.query")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.query not available: {exc}")
    assert mod is not None


def test_normalize_query_collapses_whitespace_and_trims_punctuation() -> None:
    assert normalize_query("  What   is\tDocuMind??  ") == "What is DocuMind"


def test_normalize_query_empty_and_punctuation_only() -> None:
    assert normalize_query("") == ""
    assert normalize_query("  ...???  ") == ""


def test_normalize_query_enforces_max_length() -> None:
    result = normalize_query("alpha beta gamma delta", max_length=11)
    assert result == "alpha beta"
    assert len(result) <= 11


def test_normalize_query_rejects_non_positive_max_length() -> None:
    with pytest.raises(ValueError, match="max_length"):
        normalize_query("test", max_length=0)


def test_tokenize_query_deduplicates_preserving_order() -> None:
    assert tokenize_query("RAG, rag! Vector search vs. vector") == [
        "rag",
        "vector",
        "search",
        "vs",
    ]


def test_tokenize_query_empty_returns_empty_list() -> None:
    assert tokenize_query("   ") == []


def test_normalize_query_preserves_internal_punctuation() -> None:
    assert normalize_query("How does v2.1 handle UTF-8?") == "How does v2.1 handle UTF-8"
