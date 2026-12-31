"""Information retrieval quality metrics: Recall, Precision, MRR, MAP, and NDCG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class QueryJudgment:
    """Ranked retrieved document IDs paired with ground-truth relevance scores."""

    query_id: str
    retrieved_ids: tuple[str, ...]
    relevance: dict[str, float]

    def relevant_ids(self) -> set[str]:
        """Return all document IDs with strictly positive relevance."""
        return {doc_id for doc_id, score in self.relevance.items() if score > 0}


@dataclass(frozen=True)
class RetrievalMetricSummary:
    """Aggregated retrieval metrics averaged across evaluated queries."""

    query_count: int
    k: int
    recall_at_k: float
    precision_at_k: float
    hit_rate_at_k: float
    mrr: float
    map_score: float
    ndcg_at_k: float


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be a positive integer")


def _unique_prefix(retrieved_ids: Sequence[str], k: int) -> list[str]:
    """Deduplicate retrieved IDs preserving first-seen rank order up to ``k``."""
    seen: set[str] = set()
    result: list[str] = []
    for doc_id in retrieved_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        result.append(doc_id)
        if len(result) >= k:
            break
    return result


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str] | frozenset[str], k: int) -> float:
    """Fraction of relevant items retrieved within the top ``k`` results."""
    _validate_k(k)
    if not relevant_ids:
        return 0.0
    top_k = _unique_prefix(retrieved_ids, k)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Fraction of the top ``k`` retrieved slots that are relevant."""
    _validate_k(k)
    top_k = _unique_prefix(retrieved_ids, k)
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str] | frozenset[str], k: int) -> float:
    """Return 1.0 if at least one relevant item appears in the top ``k``, else 0.0."""
    _validate_k(k)
    return 1.0 if any(doc_id in relevant_ids for doc_id in _unique_prefix(retrieved_ids, k)) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: set[str] | frozenset[str]) -> float:
    """Reciprocal of the 1-based rank of the first relevant result (0.0 if absent)."""
    seen: set[str] = set()
    rank = 0
    for doc_id in retrieved_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved_ids: Sequence[str], relevant_ids: set[str] | frozenset[str]) -> float:
    """Compute Average Precision (AP) across the full ranked list."""
    if not relevant_ids:
        return 0.0
    seen: set[str] = set()
    hits = 0
    precision_sum = 0.0
    rank = 0
    for doc_id in retrieved_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_ids)


def dcg_at_k(retrieved_ids: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """Discounted Cumulative Gain at ``k`` using exponential gain."""
    _validate_k(k)
    total = 0.0
    for rank, doc_id in enumerate(_unique_prefix(retrieved_ids, k), start=1):
        gain = max(0.0, float(relevance.get(doc_id, 0.0)))
        if gain > 0.0:
            total += ((2.0 ** gain) - 1.0) / math.log2(rank + 1)
    return total


def ndcg_at_k(retrieved_ids: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at ``k`` in ``[0.0, 1.0]``."""
    _validate_k(k)
    ideal_gains = sorted((max(0.0, float(g)) for g in relevance.values() if g > 0), reverse=True)[:k]
    idcg = sum(((2.0 ** gain) - 1.0) / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved_ids, relevance, k) / idcg


def evaluate_retrieval(judgments: Sequence[QueryJudgment], *, k: int = 10) -> RetrievalMetricSummary:
    """Compute mean Recall@k, Precision@k, Hit@k, MRR, MAP, and NDCG@k."""
    _validate_k(k)
    if not judgments:
        return RetrievalMetricSummary(0, k, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    count = len(judgments)
    sum_recall = 0.0
    sum_precision = 0.0
    sum_hit = 0.0
    sum_rr = 0.0
    sum_ap = 0.0
    sum_ndcg = 0.0

    for item in judgments:
        rel_ids = item.relevant_ids()
        sum_recall += recall_at_k(item.retrieved_ids, rel_ids, k)
        sum_precision += precision_at_k(item.retrieved_ids, rel_ids, k)
        sum_hit += hit_at_k(item.retrieved_ids, rel_ids, k)
        sum_rr += reciprocal_rank(item.retrieved_ids, rel_ids)
        sum_ap += average_precision(item.retrieved_ids, rel_ids)
        sum_ndcg += ndcg_at_k(item.retrieved_ids, item.relevance, k)

    return RetrievalMetricSummary(
        query_count=count,
        k=k,
        recall_at_k=round(sum_recall / count, 4),
        precision_at_k=round(sum_precision / count, 4),
        hit_rate_at_k=round(sum_hit / count, 4),
        mrr=round(sum_rr / count, 4),
        map_score=round(sum_ap / count, 4),
        ndcg_at_k=round(sum_ndcg / count, 4),
    )


def evaluate_multiple_k(
    judgments: Sequence[QueryJudgment],
    cutoffs: Sequence[int] = (1, 3, 5, 10),
) -> dict[int, RetrievalMetricSummary]:
    """Evaluate a judgment suite across multiple rank cutoffs."""
    return {cutoff: evaluate_retrieval(judgments, k=cutoff) for cutoff in cutoffs}
