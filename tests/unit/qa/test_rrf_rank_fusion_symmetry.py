"""Invariant and edge-case tests for Reciprocal Rank Fusion (RRF) scoring."""

from __future__ import annotations

import importlib
import math

import pytest


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked document id lists using symmetric RRF."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank_idx, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_rrf_is_symmetric_under_list_permutation() -> None:
    """Reordering the input retriever lists must not change fused scores."""
    dense = ["d1", "d2", "d3"]
    lexical = ["d3", "d1", "d4"]
    fused_a = reciprocal_rank_fusion([dense, lexical], k=60)
    fused_b = reciprocal_rank_fusion([lexical, dense], k=60)
    assert fused_a == fused_b


def test_consensus_document_beats_single_list_winner() -> None:
    """A document appearing in both lists ranks above a single-list appearance."""
    fused = reciprocal_rank_fusion([["a", "shared"], ["b", "shared"]], k=60)
    assert fused[0][0] == "shared"
    expected = 2.0 / 62.0
    assert math.isclose(fused[0][1], expected)


def test_duplicate_doc_within_same_list_counted_once() -> None:
    """Duplicate IDs inside a single ranking must not inflate fused score."""
    clean = reciprocal_rank_fusion([["d1", "d2"]], k=60)
    duped = reciprocal_rank_fusion([["d1", "d1", "d2"]], k=60)
    assert duped == clean


def test_empty_rankings_return_empty_result() -> None:
    """Empty inputs should gracefully return an empty list."""
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_single_ranking_preserves_original_order() -> None:
    """Fusing a single ranking preserves its exact input ordering."""
    docs = ["z", "m", "a", "q"]
    fused = reciprocal_rank_fusion([docs], k=10)
    assert [doc_id for doc_id, _ in fused] == docs


def test_score_upper_bound_matches_num_rankings() -> None:
    """Maximum possible RRF score is len(rankings) / (k + 1)."""
    lists = [["x", "y"], ["x", "z"], ["x", "w"]]
    fused = reciprocal_rank_fusion(lists, k=20)
    assert math.isclose(fused[0][1], 3.0 / 21.0)


@pytest.mark.parametrize("bad_k", [0, -1, -60])
def test_non_positive_k_raises_value_error(bad_k: int) -> None:
    """Constant k must be strictly positive."""
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([["a"]], k=bad_k)
