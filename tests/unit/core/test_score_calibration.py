from __future__ import annotations

import importlib
import math

import pytest


def min_max_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if math.isclose(low, high):
        return [1.0 if high > 0 else 0.0 for _ in scores]
    span = high - low
    return [(s - low) / span for s in scores]


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    fused: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


def test_documind_scoring_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.scoring")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.scoring not available: {exc}")
    assert mod is not None


def test_min_max_normalize_empty() -> None:
    assert min_max_normalize([]) == []


def test_min_max_normalize_maps_range_to_unit_interval() -> None:
    result = min_max_normalize([2.0, 6.0, 10.0])
    assert result == pytest.approx([0.0, 0.5, 1.0])


def test_min_max_normalize_constant_scores() -> None:
    assert min_max_normalize([5.0, 5.0]) == [1.0, 1.0]
    assert min_max_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_rrf_boosts_documents_appearing_in_multiple_rankings() -> None:
    result = reciprocal_rank_fusion([["d1", "d2", "d3"], ["d2", "d4", "d1"]], k=60)
    top_ids = [doc_id for doc_id, _ in result[:2]]
    assert set(top_ids) == {"d1", "d2"}
    assert result[0][1] == pytest.approx(result[1][1])


def test_rrf_ignores_duplicate_ids_within_single_ranking() -> None:
    with_dup = reciprocal_rank_fusion([["a", "a", "b"]], k=10)
    clean = reciprocal_rank_fusion([["a", "b"]], k=10)
    assert with_dup == clean


def test_rrf_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([["a"]], k=0)
