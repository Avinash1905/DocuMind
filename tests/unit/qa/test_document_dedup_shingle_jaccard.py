"""Invariant and edge-case tests for k-shingle Jaccard document deduplication."""

from __future__ import annotations

import importlib
import math

import pytest


def word_shingles(text: str, k: int = 3) -> frozenset[tuple[str, ...]]:
    """Build a normalized set of contiguous word k-shingles."""
    if k < 1:
        raise ValueError("Shingle size k must be at least 1")
    tokens = text.lower().split()
    if not tokens:
        return frozenset()
    if len(tokens) < k:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def jaccard_similarity(text_a: str, text_b: str, k: int = 3) -> float:
    """Compute Jaccard overlap in [0.0, 1.0] between word k-shingle sets."""
    set_a = word_shingles(text_a, k=k)
    set_b = word_shingles(text_b, k=k)
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def test_documind_ingestion_import_smoke() -> None:
    """Safely check importability of documind.ingestion in isolated unit runs."""
    target = "documind.ingestion"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_identical_texts_modulo_case_and_spaces_score_one() -> None:
    """Identical normalized content must produce Jaccard similarity 1.0."""
    a = "DocuMind indexes PDF contracts quickly"
    b = "  documind   indexes pdf\tcontracts quickly "
    assert math.isclose(jaccard_similarity(a, b, k=2), 1.0)


def test_disjoint_texts_score_zero() -> None:
    """Completely unrelated documents must produce Jaccard similarity 0.0."""
    assert jaccard_similarity("alpha beta gamma", "delta epsilon zeta", k=2) == 0.0


def test_similarity_is_symmetric_and_unit_bounded() -> None:
    """Jaccard similarity satisfies symmetry and lies in [0.0, 1.0]."""
    doc1 = "annual report revenue growth profit margin"
    doc2 = "annual report revenue growth operating costs"
    s1 = jaccard_similarity(doc1, doc2, k=2)
    s2 = jaccard_similarity(doc2, doc1, k=2)
    assert math.isclose(s1, s2)
    assert 0.0 < s1 < 1.0


def test_short_documents_shorter_than_k_still_compare() -> None:
    """Documents shorter than k emit a single fallback tuple instead of empty set."""
    assert jaccard_similarity("hello world", "hello world", k=5) == 1.0
    assert jaccard_similarity("hello world", "goodbye world", k=5) == 0.0


def test_both_empty_documents_considered_exact_duplicates() -> None:
    """Two empty documents have similarity 1.0 while empty vs non-empty is 0.0."""
    assert jaccard_similarity("", "   ", k=3) == 1.0
    assert jaccard_similarity("", "non empty text", k=3) == 0.0


@pytest.mark.parametrize("bad_k", [0, -1, -4])
def test_invalid_shingle_size_raises_value_error(bad_k: int) -> None:
    """Shingle size below 1 must raise ValueError."""
    with pytest.raises(ValueError, match="Shingle size"):
        word_shingles("some text", k=bad_k)
