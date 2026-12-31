"""Hybrid dense + lexical retriever with RRF and weighted score fusion."""

from __future__ import annotations

from collections.abc import Sequence

from documind.knowledge.base import (
    EmbeddingProvider,
    FilterPredicate,
    LexicalIndex,
    Reranker,
    SearchHit,
    VectorIndex,
)


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchHit]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[SearchHit]:
    """Fuse multiple ranked `SearchHit` lists using Reciprocal Rank Fusion."""
    if not result_lists:
        return []
    if weights is None:
        weights = [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights length must match result_lists length")

    scores: dict[str, float] = {}
    exemplars: dict[str, SearchHit] = {}
    sources: dict[str, set[str]] = {}

    for weight, hits in zip(weights, result_lists):
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weight / (k + rank)
            if hit.chunk_id not in exemplars:
                exemplars[hit.chunk_id] = hit
            sources.setdefault(hit.chunk_id, set()).add(hit.source)

    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    fused: list[SearchHit] = []
    for idx, (cid, score) in enumerate(ordered, start=1):
        base = exemplars[cid]
        fused.append(
            SearchHit(
                chunk_id=cid,
                doc_id=base.doc_id,
                text=base.text,
                score=round(score, 6),
                metadata=dict(base.metadata),
                source="+".join(sorted(sources[cid])),
                rank=idx,
            )
        )
    return fused


def _minmax_normalize(hits: Sequence[SearchHit]) -> dict[str, float]:
    if not hits:
        return {}
    vals = [h.score for h in hits]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span == 0.0:
        return {h.chunk_id: 1.0 for h in hits}
    return {h.chunk_id: (h.score - lo) / span for h in hits}


def weighted_score_fusion(
    dense_hits: Sequence[SearchHit],
    lexical_hits: Sequence[SearchHit],
    *,
    dense_weight: float = 0.6,
) -> list[SearchHit]:
    """Blend dense and lexical hits via min-max normalized weighted sum."""
    if not 0.0 <= dense_weight <= 1.0:
        raise ValueError("dense_weight must be in [0, 1]")
    lex_weight = 1.0 - dense_weight

    d_norm = _minmax_normalize(dense_hits)
    l_norm = _minmax_normalize(lexical_hits)

    exemplars: dict[str, SearchHit] = {}
    sources: dict[str, set[str]] = {}
    for hit in [*dense_hits, *lexical_hits]:
        if hit.chunk_id not in exemplars:
            exemplars[hit.chunk_id] = hit
        sources.setdefault(hit.chunk_id, set()).add(hit.source)

    combined: list[tuple[str, float]] = []
    for cid in exemplars:
        score = dense_weight * d_norm.get(cid, 0.0) + lex_weight * l_norm.get(cid, 0.0)
        combined.append((cid, score))

    combined.sort(key=lambda pair: (-pair[1], pair[0]))
    fused: list[SearchHit] = []
    for idx, (cid, score) in enumerate(combined, start=1):
        base = exemplars[cid]
        fused.append(
            SearchHit(
                chunk_id=cid,
                doc_id=base.doc_id,
                text=base.text,
                score=round(score, 6),
                metadata=dict(base.metadata),
                source="+".join(sorted(sources[cid])),
                rank=idx,
            )
        )
    return fused


class HybridRetriever:
    """Combine a `VectorIndex` and a `LexicalIndex` with optional reranking."""

    def __init__(
        self,
        vector_index: VectorIndex,
        lexical_index: LexicalIndex,
        embedder: EmbeddingProvider,
        *,
        fusion: str = "rrf",
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        candidate_multiplier: int = 3,
        reranker: Reranker | None = None,
    ) -> None:
        if fusion not in {"rrf", "weighted"}:
            raise ValueError(f"Unsupported fusion mode: {fusion}")
        self.vector_index = vector_index
        self.lexical_index = lexical_index
        self.embedder = embedder
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.candidate_multiplier = max(1, candidate_multiplier)
        self.reranker = reranker

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Run dual retrieval, fuse rankings, and optionally apply a reranker."""
        if top_k <= 0 or not query.strip():
            return []

        fetch_k = top_k * self.candidate_multiplier
        q_vec = self.embedder.embed(query)
        dense_hits = self.vector_index.query(q_vec, top_k=fetch_k, filter_fn=filter_fn)
        lexical_hits = self.lexical_index.search(query, top_k=fetch_k, filter_fn=filter_fn)

        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion(
                [dense_hits, lexical_hits],
                k=self.rrf_k,
                weights=[self.dense_weight, 1.0 - self.dense_weight],
            )
        else:
            fused = weighted_score_fusion(
                dense_hits,
                lexical_hits,
                dense_weight=self.dense_weight,
            )

        if self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return fused[:top_k]
