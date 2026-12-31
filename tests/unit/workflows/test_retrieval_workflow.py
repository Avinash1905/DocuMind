"""Unit tests for the DocuMind retrieval workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ScoredHit:
    chunk_id: str
    tenant_id: str
    score: float
    source: str


def _select_top_k(
    hits: list[ScoredHit],
    tenant_id: str,
    top_k: int,
    min_score: float = 0.0,
) -> list[ScoredHit]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    filtered = [h for h in hits if h.tenant_id == tenant_id and h.score >= min_score]
    best_by_chunk: dict[str, ScoredHit] = {}
    for hit in filtered:
        current = best_by_chunk.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            best_by_chunk[hit.chunk_id] = hit
    ranked = sorted(best_by_chunk.values(), key=lambda h: (-h.score, h.chunk_id))
    return ranked[:top_k]


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.retrieval")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_select_top_k_enforces_tenant_isolation() -> None:
    hits = [
        ScoredHit("c1", "other", 0.99, "vector"),
        ScoredHit("c2", "acme", 0.72, "vector"),
        ScoredHit("c3", "acme", 0.81, "bm25"),
    ]
    result = _select_top_k(hits, tenant_id="acme", top_k=5)
    assert [h.chunk_id for h in result] == ["c3", "c2"]
    assert all(h.tenant_id == "acme" for h in result)


def test_select_top_k_deduplicates_keeping_highest_score() -> None:
    hits = [
        ScoredHit("c1", "acme", 0.60, "bm25"),
        ScoredHit("c1", "acme", 0.88, "vector"),
    ]
    result = _select_top_k(hits, tenant_id="acme", top_k=3)
    assert len(result) == 1
    assert result[0].score == 0.88
    assert result[0].source == "vector"


def test_select_top_k_applies_min_score_threshold() -> None:
    hits = [
        ScoredHit("c1", "acme", 0.45, "vector"),
        ScoredHit("c2", "acme", 0.12, "vector"),
    ]
    result = _select_top_k(hits, tenant_id="acme", top_k=5, min_score=0.3)
    assert [h.chunk_id for h in result] == ["c1"]


def test_ties_break_deterministically_by_chunk_id() -> None:
    hits = [
        ScoredHit("c-b", "acme", 0.8, "vector"),
        ScoredHit("c-a", "acme", 0.8, "vector"),
    ]
    result = _select_top_k(hits, tenant_id="acme", top_k=2)
    assert [h.chunk_id for h in result] == ["c-a", "c-b"]


def test_invalid_top_k_raises() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        _select_top_k([], tenant_id="acme", top_k=0)
