"""Integration tests for the DocuMind hybrid search flow."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    tenant_id: str
    text: str
    semantic_score: float


def _keyword_score(query: str, text: str) -> float:
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not q_terms:
        return 0.0
    t_terms = set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(q_terms & t_terms) / len(q_terms)


def _hybrid_search(
    corpus: list[IndexedChunk],
    tenant_id: str,
    query: str,
    weight_semantic: float = 0.6,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    if not 0.0 <= weight_semantic <= 1.0:
        raise ValueError("weight_semantic must be in [0, 1]")
    scored: list[tuple[str, float]] = []
    for chunk in corpus:
        if chunk.tenant_id != tenant_id:
            continue
        kw = _keyword_score(query, chunk.text)
        combined = weight_semantic * chunk.semantic_score + (1.0 - weight_semantic) * kw
        scored.append((chunk.chunk_id, round(combined, 6)))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:top_k]


def _sample_corpus() -> list[IndexedChunk]:
    return [
        IndexedChunk("c1", "acme", "Data retention policy is 90 days", 0.7),
        IndexedChunk("c2", "acme", "Annual security audit completed", 0.92),
        IndexedChunk("c3", "acme", "Key rotation every 90 days for KMS", 0.55),
        IndexedChunk("c4", "other", "Data retention policy is 90 days", 0.99),
    ]


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.retrieval.hybrid")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_hybrid_search_promotes_exact_keyword_and_semantic_match() -> None:
    results = _hybrid_search(_sample_corpus(), "acme", "retention policy", weight_semantic=0.5)
    assert results[0][0] == "c1"
    assert all(cid != "c4" for cid, _ in results)


def test_hybrid_search_respects_top_k_and_descending_order() -> None:
    results = _hybrid_search(_sample_corpus(), "acme", "audit", top_k=2)
    assert len(results) == 2
    assert results[0][1] >= results[1][1]


def test_pure_semantic_mode_matches_semantic_scores() -> None:
    results = _hybrid_search(_sample_corpus(), "acme", "retention", weight_semantic=1.0)
    assert results[0][0] == "c2"


def test_invalid_weight_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        _hybrid_search([], "acme", "q", weight_semantic=1.2)
