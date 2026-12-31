"""Lexical cross-encoder, MMR diversity, and chained rerankers."""

from __future__ import annotations

from collections.abc import Sequence
import math

from documind.knowledge.base import (
    EmbeddingProvider,
    Reranker,
    SearchHit,
    cosine_similarity,
    tokenize_terms,
)


def _min_span_proximity(query_terms: list[str], doc_terms: list[str]) -> float:
    if len(query_terms) < 2 or not doc_terms:
        return 0.0
    target = set(query_terms)
    positions: dict[str, list[int]] = {}
    for idx, tok in enumerate(doc_terms):
        if tok in target:
            positions.setdefault(tok, []).append(idx)
    if len(positions) < 2:
        return 0.0
    first_hits = sorted(pos_list[0] for pos_list in positions.values())
    span = first_hits[-1] - first_hits[0] + 1
    return 1.0 / (1.0 + math.log(max(span, 1)))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class LexicalCrossEncoderReranker:
    """Feature-based lexical cross-encoder approximating query-document interaction."""

    def __init__(
        self,
        *,
        coverage_weight: float = 0.45,
        phrase_weight: float = 0.25,
        proximity_weight: float = 0.15,
        prior_weight: float = 0.15,
    ) -> None:
        self.coverage_weight = coverage_weight
        self.phrase_weight = phrase_weight
        self.proximity_weight = proximity_weight
        self.prior_weight = prior_weight

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Score hits by query coverage, exact phrase match, proximity, and prior score."""
        if not hits:
            return []
        q_norm = " ".join(query.lower().split())
        q_terms = list(dict.fromkeys(tokenize_terms(query, remove_stopwords=True, min_len=2)))
        q_set = set(q_terms)

        prior_vals = [h.score for h in hits]
        lo, hi = min(prior_vals), max(prior_vals)
        span = hi - lo

        rescored: list[SearchHit] = []
        for hit in hits:
            d_terms = tokenize_terms(hit.text, remove_stopwords=True, min_len=2)
            d_set = set(d_terms)
            coverage = len(q_set & d_set) / len(q_set) if q_set else 0.0
            d_norm = " ".join(hit.text.lower().split())
            phrase_boost = 1.0 if q_norm and q_norm in d_norm else 0.0
            proximity = _min_span_proximity(q_terms, d_terms)
            prior_norm = ((hit.score - lo) / span) if span > 0.0 else 1.0

            combined = (
                self.coverage_weight * coverage
                + self.phrase_weight * phrase_boost
                + self.proximity_weight * proximity
                + self.prior_weight * prior_norm
            )
            rescored.append(
                SearchHit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    text=hit.text,
                    score=round(combined, 6),
                    metadata=dict(hit.metadata),
                    source=f"{hit.source}:rerank",
                    rank=0,
                )
            )

        rescored.sort(key=lambda h: (-h.score, h.chunk_id))
        if top_k is not None:
            rescored = rescored[: max(0, top_k)]
        for idx, hit in enumerate(rescored, start=1):
            hit.rank = idx
        return rescored


class MMRReranker:
    """Maximal Marginal Relevance reranker promoting relevant yet diverse results."""

    def __init__(
        self,
        *,
        lambda_param: float = 0.65,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        if not 0.0 <= lambda_param <= 1.0:
            raise ValueError("lambda_param must be in [0, 1]")
        self.lambda_param = lambda_param
        self.embedder = embedder

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Iteratively select hits maximizing relevance minus redundancy."""
        if not hits:
            return []
        limit = len(hits) if top_k is None else max(0, min(top_k, len(hits)))
        if limit == 0:
            return []

        candidates = list(hits)
        scores = [h.score for h in candidates]
        lo, hi = min(scores), max(scores)
        span = hi - lo
        rel = [((s - lo) / span) if span > 0.0 else 1.0 for s in scores]

        if self.embedder is not None:
            vectors = self.embedder.embed_batch([h.text for h in candidates])
            sim_fn = lambda i, j: max(0.0, cosine_similarity(vectors[i], vectors[j]))
        else:
            term_sets = [set(tokenize_terms(h.text)) for h in candidates]
            sim_fn = lambda i, j: _jaccard(term_sets[i], term_sets[j])

        selected: list[int] = []
        remaining = list(range(len(candidates)))

        while remaining and len(selected) < limit:
            best_idx = -1
            best_mmr = float("-inf")
            for idx in remaining:
                redundancy = max((sim_fn(idx, s) for s in selected), default=0.0)
                mmr_score = self.lambda_param * rel[idx] - (1.0 - self.lambda_param) * redundancy
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)

        output: list[SearchHit] = []
        for rank, idx in enumerate(selected, start=1):
            base = candidates[idx]
            output.append(
                SearchHit(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    text=base.text,
                    score=round(base.score, 6),
                    metadata=dict(base.metadata),
                    source=f"{base.source}:mmr",
                    rank=rank,
                )
            )
        return output


class ChainedReranker:
    """Apply a sequence of `Reranker` instances in order."""

    def __init__(self, rerankers: Sequence[Reranker]) -> None:
        self._rerankers = list(rerankers)

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        current = list(hits)
        for idx, reranker in enumerate(self._rerankers):
            is_last = idx == len(self._rerankers) - 1
            current = reranker.rerank(query, current, top_k=top_k if is_last else None)
        return current
