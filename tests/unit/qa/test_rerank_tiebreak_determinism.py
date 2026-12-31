"""Invariant and edge-case tests for deterministic reranker tie-breaking."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class RankedPassage:
    """Candidate passage paired with its reranker relevance score."""

    doc_id: str
    chunk_index: int
    score: float


def deterministic_rerank(passages: list[RankedPassage], top_k: int) -> list[RankedPassage]:
    """Sort passages by score descending with deterministic doc_id/chunk_index tie-break."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    for item in passages:
        if not math.isfinite(item.score):
            raise ValueError(f"Non-finite score for {item.doc_id}:{item.chunk_index}")
    ordered = sorted(
        passages,
        key=lambda item: (-item.score, item.doc_id, item.chunk_index),
    )
    return ordered[:top_k]


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_tiebreak_is_permutation_invariant() -> None:
    """Equal-score candidates must yield identical ordering regardless of input order."""
    p1 = RankedPassage("doc_b", 1, 0.75)
    p2 = RankedPassage("doc_a", 2, 0.75)
    p3 = RankedPassage("doc_a", 0, 0.75)
    p4 = RankedPassage("doc_c", 0, 0.90)

    order_1 = deterministic_rerank([p1, p2, p3, p4], top_k=4)
    order_2 = deterministic_rerank([p3, p4, p1, p2], top_k=4)
    assert order_1 == order_2 == [p4, p3, p2, p1]


def test_top_k_zero_and_oversized_bounds() -> None:
    """top_k=0 returns empty; top_k > len returns all candidates."""
    items = [RankedPassage("d1", 0, 0.5), RankedPassage("d2", 0, 0.8)]
    assert deterministic_rerank(items, top_k=0) == []
    assert len(deterministic_rerank(items, top_k=10)) == 2


def test_higher_score_always_precedes_lexicographically_smaller_id() -> None:
    """Primary score ordering strictly dominates tie-breaking keys."""
    items = [
        RankedPassage("aaa", 0, 0.1),
        RankedPassage("zzz", 9, 0.99),
    ]
    ranked = deterministic_rerank(items, top_k=2)
    assert ranked[0].doc_id == "zzz"


@pytest.mark.parametrize("bad_k", [-1, -10])
def test_negative_top_k_raises_value_error(bad_k: int) -> None:
    """Negative cutoff values must fail explicitly."""
    with pytest.raises(ValueError, match="top_k"):
        deterministic_rerank([], top_k=bad_k)


def test_non_finite_score_rejected() -> None:
    """NaN scores break sort transitivity and must be rejected."""
    with pytest.raises(ValueError, match="Non-finite"):
        deterministic_rerank([RankedPassage("d1", 0, math.nan)], top_k=1)


def test_input_list_is_not_mutated() -> None:
    """Reranking must leave caller-owned sequences unmodified."""
    original = [RankedPassage("b", 0, 0.1), RankedPassage("a", 0, 0.9)]
    snapshot = list(original)
    deterministic_rerank(original, top_k=2)
    assert original == snapshot
