"""Extractive document summarization via the TextRank algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

from documind.knowledge.base import tokenize_terms

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


@dataclass(slots=True)
class SentenceScore:
    """Scored candidate sentence with its original position in the document."""

    index: int
    text: str
    score: float


@dataclass(slots=True)
class SummaryResult:
    """Extractive summary output containing selected sentences and metadata."""

    summary: str
    sentences: list[SentenceScore] = field(default_factory=list)
    total_sentences: int = 0
    compression_ratio: float = 0.0


class TextRankSummarizer:
    """Rank and extract key sentences using damped TextRank power iteration."""

    def __init__(
        self,
        *,
        damping: float = 0.85,
        max_iterations: int = 50,
        tolerance: float = 1e-5,
        lead_bias: float = 0.05,
        min_sentence_chars: int = 25,
    ) -> None:
        if not 0.0 < damping < 1.0:
            raise ValueError("damping must be strictly between 0 and 1")
        self.damping = damping
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.lead_bias = lead_bias
        self.min_sentence_chars = min_sentence_chars

    def split_sentences(self, text: str) -> list[str]:
        """Split raw document text into clean candidate sentences."""
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return []
        raw = _SENT_RE.split(normalized)
        return [s.strip() for s in raw if len(s.strip()) >= self.min_sentence_chars]

    def summarize(
        self,
        text: str,
        *,
        max_sentences: int = 3,
        ratio: float | None = None,
        preserve_order: bool = True,
    ) -> SummaryResult:
        """Select the highest-ranked sentences from `text`."""
        sentences = self.split_sentences(text)
        if not sentences:
            cleaned = text.strip()
            return SummaryResult(
                summary=cleaned,
                sentences=[SentenceScore(0, cleaned, 1.0)] if cleaned else [],
                total_sentences=1 if cleaned else 0,
                compression_ratio=1.0 if cleaned else 0.0,
            )

        if ratio is not None:
            target = max(1, round(len(sentences) * max(0.05, min(1.0, ratio))))
        else:
            target = max(1, min(max_sentences, len(sentences)))

        if target >= len(sentences):
            ranked = [SentenceScore(i, s, 1.0 / len(sentences)) for i, s in enumerate(sentences)]
            return SummaryResult(
                summary=" ".join(sentences),
                sentences=ranked,
                total_sentences=len(sentences),
                compression_ratio=1.0,
            )

        scores = self._textrank(sentences)
        if self.lead_bias > 0.0:
            denom = max(len(sentences) - 1, 1)
            scores = [
                score * (1.0 + self.lead_bias * (1.0 - idx / denom))
                for idx, score in enumerate(scores)
            ]

        scored_items = [
            SentenceScore(index=idx, text=sent, score=round(score, 6))
            for idx, (sent, score) in enumerate(zip(sentences, scores))
        ]
        top_items = sorted(scored_items, key=lambda item: item.score, reverse=True)[:target]
        if preserve_order:
            top_items.sort(key=lambda item: item.index)

        summary_text = " ".join(item.text for item in top_items)
        compression = round(len(summary_text) / max(len(text), 1), 4)
        return SummaryResult(
            summary=summary_text,
            sentences=top_items,
            total_sentences=len(sentences),
            compression_ratio=compression,
        )

    def _textrank(self, sentences: list[str]) -> list[float]:
        n = len(sentences)
        term_sets = [set(tokenize_terms(s)) for s in sentences]
        weights: list[list[float]] = [[0.0] * n for _ in range(n)]
        out_sums: list[float] = [0.0] * n

        for i in range(n):
            for j in range(i + 1, n):
                sim = self._sentence_similarity(term_sets[i], term_sets[j])
                if sim > 0.0:
                    weights[i][j] = sim
                    weights[j][i] = sim
                    out_sums[i] += sim
                    out_sums[j] += sim

        ranks = [1.0 / n] * n
        base = (1.0 - self.damping) / n

        for _ in range(self.max_iterations):
            new_ranks = [base] * n
            dangling = sum(ranks[i] for i in range(n) if out_sums[i] == 0.0)
            dangling_share = self.damping * dangling / n

            for i in range(n):
                incoming = 0.0
                for j in range(n):
                    if weights[j][i] > 0.0 and out_sums[j] > 0.0:
                        incoming += ranks[j] * (weights[j][i] / out_sums[j])
                new_ranks[i] += self.damping * incoming + dangling_share

            delta = max(abs(new_ranks[i] - ranks[i]) for i in range(n))
            ranks = new_ranks
            if delta < self.tolerance:
                break

        return ranks

    @staticmethod
    def _sentence_similarity(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        overlap = len(a & b)
        if overlap == 0:
            return 0.0
        denom = math.log(len(a) + 1.0) + math.log(len(b) + 1.0)
        return overlap / denom if denom > 0.0 else 0.0
