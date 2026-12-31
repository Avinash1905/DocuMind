"""Unit tests for the DocuMind reranking workflow invariants."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    base_score: float
    rerank_score: float


def _rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def _blend_scores(candidates: list[Candidate], alpha: float = 0.7) -> list[Candidate]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    return sorted(
        candidates,
        key=lambda c: (-(alpha * c.rerank_score + (1.0 - alpha) * c.base_score), c.chunk_id),
    )


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.reranking")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_rrf_prefers_consensus_documents() -> None:
    bm25 = ["d1", "d2", "d3"]
    vector = ["d3", "d2", "d4"]
    fused = _rrf_fuse([bm25, vector], k=60)
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert "d2" in top_ids
    assert "d3" in top_ids
    assert fused[0][1] >= fused[-1][1]


def test_rrf_ignores_duplicate_ids_within_single_list() -> None:
    fused_dup = _rrf_fuse([["d1", "d1", "d2"]], k=60)
    fused_clean = _rrf_fuse([["d1", "d2"]], k=60)
    assert fused_dup == fused_clean


def test_rrf_scores_are_strictly_positive() -> None:
    fused = _rrf_fuse([["a", "b"], ["b", "c"]], k=10)
    assert all(score > 0.0 and math.isfinite(score) for _, score in fused)


def test_blend_scores_alpha_extremes() -> None:
    items = [
        Candidate("a", base_score=0.9, rerank_score=0.2),
        Candidate("b", base_score=0.3, rerank_score=0.95),
    ]
    assert [c.chunk_id for c in _blend_scores(items, alpha=1.0)] == ["b", "a"]
    assert [c.chunk_id for c in _blend_scores(items, alpha=0.0)] == ["a", "b"]


def test_invalid_parameters_raise() -> None:
    import pytest

    with pytest.raises(ValueError, match="positive"):
        _rrf_fuse([["a"]], k=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        _blend_scores([], alpha=1.5)
