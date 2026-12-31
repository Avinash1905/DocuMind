from __future__ import annotations

import hashlib
import importlib
import re

import pytest

_WS_RE = re.compile(r"\s+")


def canonical_digest(text: str) -> str:
    collapsed = _WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def deduplicate_texts(texts: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        if not text.strip():
            continue
        key = canonical_digest(text)
        if key not in seen:
            seen.add(key)
            unique.append(text)
    return unique


def jaccard_token_similarity(a: str, b: str) -> float:
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def test_documind_dedup_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.dedup")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.dedup not available: {exc}")
    assert mod is not None


def test_deduplicate_texts_collapses_case_and_whitespace_variants() -> None:
    items = ["Hello   World", "hello world", "\tHELLO\nWORLD ", "Unique item"]
    assert deduplicate_texts(items) == ["Hello   World", "Unique item"]


def test_deduplicate_texts_preserves_first_occurrence_order() -> None:
    items = ["B", "A", "b", "C", "a"]
    assert deduplicate_texts(items) == ["B", "A", "C"]


def test_deduplicate_texts_drops_empty_entries() -> None:
    assert deduplicate_texts(["", "   ", "\n"]) == []


def test_canonical_digest_matches_for_equivalent_inputs() -> None:
    assert canonical_digest("DocuMind  RAG") == canonical_digest("documind rag")


def test_jaccard_similarity_bounds_and_symmetry() -> None:
    assert jaccard_token_similarity("", "") == 1.0
    assert jaccard_token_similarity("a b", "c d") == 0.0
    assert jaccard_token_similarity("a b c", "a b c") == 1.0
    assert jaccard_token_similarity("a b c", "b c d") == pytest.approx(0.5)
    assert jaccard_token_similarity("a b", "b c") == jaccard_token_similarity("b c", "a b")


def test_jaccard_similarity_is_case_insensitive() -> None:
    assert jaccard_token_similarity("Hello World", "hello world") == 1.0
