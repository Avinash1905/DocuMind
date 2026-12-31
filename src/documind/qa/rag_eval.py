"""RAG faithfulness, relevance, and reference-answer evaluation metrics."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from documind.qa.citations import split_sentences, strip_citations

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does",
        "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "them", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "with", "would", "could", "should",
    }
)


@dataclass(frozen=True)
class RAGSample:
    """Single RAG interaction submitted for quality evaluation."""

    sample_id: str
    question: str
    answer: str
    contexts: tuple[str, ...]
    reference_answer: str | None = None


@dataclass(frozen=True)
class RAGScore:
    """Per-sample evaluation scores across faithfulness and relevance axes."""

    sample_id: str
    faithfulness: float
    answer_relevance: float
    context_relevance: float
    reference_f1: float | None
    context_recall: float | None
    overall: float


@dataclass(frozen=True)
class RAGEvalSummary:
    """Mean evaluation metrics across a batch of RAG samples."""

    sample_count: int
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_relevance: float
    mean_reference_f1: float | None
    mean_context_recall: float | None
    mean_overall: float
    per_sample: tuple[RAGScore, ...]


def _tokens(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _WORD_RE.findall(strip_citations(text))
        if len(tok) > 1 and tok.lower() not in _STOPWORDS
    ]


def _cosine_overlap(left: Sequence[str], right: Sequence[str]) -> float:
    if not left or not right:
        return 0.0
    c_left = Counter(left)
    c_right = Counter(right)
    common = set(c_left) & set(c_right)
    dot = sum(c_left[t] * c_right[t] for t in common)
    norm_l = math.sqrt(sum(v * v for v in c_left.values()))
    norm_r = math.sqrt(sum(v * v for v in c_right.values()))
    return dot / (norm_l * norm_r) if norm_l and norm_r else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 score between a predicted answer and reference."""
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def score_faithfulness(
    answer: str,
    contexts: Sequence[str],
    *,
    claim_threshold: float = 0.45,
) -> float:
    """Fraction of answer statements grounded in the retrieved contexts."""
    sentences = split_sentences(strip_citations(answer))
    if not sentences:
        return 0.0
    context_vocab: set[str] = set()
    for ctx in contexts:
        context_vocab.update(_tokens(ctx))
    if not context_vocab:
        return 0.0

    supported = 0
    evaluated = 0
    for sentence in sentences:
        s_tokens = set(_tokens(sentence))
        if not s_tokens:
            continue
        evaluated += 1
        coverage = len(s_tokens & context_vocab) / len(s_tokens)
        if coverage >= claim_threshold:
            supported += 1
    return supported / evaluated if evaluated else 0.0


def score_answer_relevance(question: str, answer: str) -> float:
    """Measure topical alignment between question and generated answer."""
    q_tokens = _tokens(question)
    a_tokens = _tokens(answer)
    if not q_tokens or not a_tokens:
        return 0.0
    cosine = _cosine_overlap(q_tokens, a_tokens)
    recall = len(set(q_tokens) & set(a_tokens)) / len(set(q_tokens))
    return min(1.0, (0.5 * cosine) + (0.5 * recall))


def score_context_relevance(question: str, contexts: Sequence[str]) -> float:
    """Average fraction of question terms covered across retrieved contexts."""
    q_set = set(_tokens(question))
    if not q_set or not contexts:
        return 0.0
    per_ctx = [len(q_set & set(_tokens(ctx))) / len(q_set) for ctx in contexts]
    return sum(per_ctx) / len(per_ctx)


def score_context_recall(reference_answer: str, contexts: Sequence[str]) -> float:
    """Fraction of reference-answer content tokens present in retrieved contexts."""
    ref_set = set(_tokens(reference_answer))
    if not ref_set:
        return 1.0
    ctx_vocab: set[str] = set()
    for ctx in contexts:
        ctx_vocab.update(_tokens(ctx))
    return len(ref_set & ctx_vocab) / len(ref_set)


class RAGEvaluator:
    """Evaluate single samples or batches across the RAG quality triad."""

    def __init__(
        self,
        *,
        faithfulness_weight: float = 0.45,
        answer_relevance_weight: float = 0.35,
        context_relevance_weight: float = 0.20,
    ) -> None:
        total = faithfulness_weight + answer_relevance_weight + context_relevance_weight
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        self.w_faith = faithfulness_weight / total
        self.w_answer = answer_relevance_weight / total
        self.w_context = context_relevance_weight / total

    def evaluate_sample(self, sample: RAGSample) -> RAGScore:
        """Compute all RAG quality scores for a single sample."""
        faith = score_faithfulness(sample.answer, sample.contexts)
        ans_rel = score_answer_relevance(sample.question, sample.answer)
        ctx_rel = score_context_relevance(sample.question, sample.contexts)
        ref_f1 = (
            token_f1(sample.answer, sample.reference_answer)
            if sample.reference_answer is not None
            else None
        )
        ctx_rec = (
            score_context_recall(sample.reference_answer, sample.contexts)
            if sample.reference_answer is not None
            else None
        )
        overall = (self.w_faith * faith) + (self.w_answer * ans_rel) + (self.w_context * ctx_rel)
        return RAGScore(
            sample_id=sample.sample_id,
            faithfulness=round(faith, 4),
            answer_relevance=round(ans_rel, 4),
            context_relevance=round(ctx_rel, 4),
            reference_f1=round(ref_f1, 4) if ref_f1 is not None else None,
            context_recall=round(ctx_rec, 4) if ctx_rec is not None else None,
            overall=round(overall, 4),
        )

    def evaluate_batch(self, samples: Sequence[RAGSample]) -> RAGEvalSummary:
        """Evaluate multiple samples and aggregate mean quality metrics."""
        if not samples:
            return RAGEvalSummary(0, 0.0, 0.0, 0.0, None, None, 0.0, ())
        scores = tuple(self.evaluate_sample(sample) for sample in samples)
        n = len(scores)
        f1_vals = [s.reference_f1 for s in scores if s.reference_f1 is not None]
        rec_vals = [s.context_recall for s in scores if s.context_recall is not None]
        return RAGEvalSummary(
            sample_count=n,
            mean_faithfulness=round(sum(s.faithfulness for s in scores) / n, 4),
            mean_answer_relevance=round(sum(s.answer_relevance for s in scores) / n, 4),
            mean_context_relevance=round(sum(s.context_relevance for s in scores) / n, 4),
            mean_reference_f1=round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else None,
            mean_context_recall=round(sum(rec_vals) / len(rec_vals), 4) if rec_vals else None,
            mean_overall=round(sum(s.overall for s in scores) / n, 4),
            per_sample=scores,
        )
