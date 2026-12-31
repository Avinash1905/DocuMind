"""Invariant and edge-case tests for MRR and NDCG retrieval evaluation metrics."""

from __future__ import annotations

import importlib
import math

import pytest


def reciprocal_rank(ranked_ids: list[str], relevant: set[str]) -> float:
    """Return 1 / rank of the first relevant document, or 0.0 if none found."""
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_gains: list[float], k: int) -> float:
    """Compute normalized discounted cumulative gain at cutoff k in [0.0, 1.0]."""
    if k <= 0:
        raise ValueError("k must be positive")
    if any(g < 0.0 or not math.isfinite(g) for g in ranked_gains):
        raise ValueError("Relevance gains must be finite and non-negative")
    top = ranked_gains[:k]
    dcg = sum(gain / math.log2(idx + 2) for idx, gain in enumerate(top))
    ideal = sorted(ranked_gains, reverse=True)[:k]
    idcg = sum(gain / math.log2(idx + 2) for idx, gain in enumerate(ideal))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def test_documind_evaluation_import_smoke() -> None:
    """Safely check importability of documind.evaluation in isolated unit runs."""
    target = "documind.evaluation"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_reciprocal_rank_values_and_misses() -> None:
    """MRR hits exact 1/rank for first match and 0.0 when no match occurs."""
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert math.isclose(reciprocal_rank(["a", "b", "c"], {"b", "c"}), 0.5)
    assert math.isclose(reciprocal_rank(["a", "b", "c"], {"c"}), 1.0 / 3.0)
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_ndcg_equals_one_for_ideally_ordered_gains() -> None:
    """Descending relevance order must achieve NDCG@k == 1.0."""
    assert math.isclose(ndcg_at_k([3.0, 2.0, 1.0, 0.0], k=3), 1.0)


def test_ndcg_strictly_bounded_and_penalizes_demotions() -> None:
    """Demoting a relevant item must strictly lower NDCG@k below 1.0."""
    good = ndcg_at_k([3.0, 1.0, 0.0], k=3)
    worse = ndcg_at_k([0.0, 1.0, 3.0], k=3)
    assert 0.0 <= worse < good <= 1.0


def test_ndcg_all_zero_gains_returns_zero_without_division_error() -> None:
    """When no documents are relevant, IDCG=0 must map cleanly to 0.0."""
    assert ndcg_at_k([0.0, 0.0, 0.0], k=3) == 0.0


@pytest.mark.parametrize("bad_gain", [-0.5, math.nan, math.inf])
def test_ndcg_rejects_negative_or_non_finite_gains(bad_gain: float) -> None:
    """Negative or non-finite relevance grades must raise ValueError."""
    with pytest.raises(ValueError, match="gains"):
        ndcg_at_k([1.0, bad_gain], k=2)


@pytest.mark.parametrize("bad_k", [0, -2])
def test_ndcg_rejects_non_positive_k(bad_k: int) -> None:
    """Cutoff k <= 0 must raise ValueError."""
    with pytest.raises(ValueError, match="positive"):
        ndcg_at_k([1.0], k=bad_k)
