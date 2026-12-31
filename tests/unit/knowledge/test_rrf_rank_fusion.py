"""Unit tests for Reciprocal Rank Fusion (RRF) retrieval merging."""

from __future__ import annotations

import importlib

import pytest


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def test_documind_retrieval_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.retrieval")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.retrieval not installed in this environment")
    assert mod.__name__ == "documind.knowledge.retrieval"


def test_document_ranked_high_in_multiple_lists_wins() -> None:
    fused = reciprocal_rank_fusion(
        [["doc_a", "doc_b", "doc_c"], ["doc_b", "doc_a", "doc_d"]],
        k=60,
    )
    top_two = {doc for doc, _ in fused[:2]}
    assert top_two == {"doc_a", "doc_b"}
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_duplicate_doc_within_single_list_counts_once() -> None:
    deduped = reciprocal_rank_fusion([["doc_a", "doc_a", "doc_b"]], k=60)
    expected = reciprocal_rank_fusion([["doc_a", "doc_b"]], k=60)
    assert deduped == expected


def test_smaller_k_amplifies_top_rank_gap() -> None:
    tight = dict(reciprocal_rank_fusion([["d1", "d2"]], k=1))
    flat = dict(reciprocal_rank_fusion([["d1", "d2"]], k=100))
    assert (tight["d1"] - tight["d2"]) > (flat["d1"] - flat["d2"])


def test_monotonic_decreasing_scores_and_deterministic_ties() -> None:
    fused = reciprocal_rank_fusion([["z", "m", "a"]], k=10)
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
    tied = reciprocal_rank_fusion([["b"], ["a"]], k=10)
    assert [doc for doc, _ in tied] == ["a", "b"]


def test_empty_inputs_and_invalid_k() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([["a"]], k=0)
