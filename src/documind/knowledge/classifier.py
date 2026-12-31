"""Multinomial Naive Bayes document taxonomy classifier with hierarchical rollup."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

from documind.knowledge.base import tokenize_terms


@dataclass(slots=True)
class ClassificationResult:
    """Predicted taxonomy label with full probability distribution."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    taxonomy_path: list[str] = field(default_factory=list)


class TaxonomyClassifier:
    """Pure-stdlib multinomial Naive Bayes classifier for document taxonomies."""

    def __init__(self, *, alpha: float = 1.0, min_token_len: int = 2) -> None:
        if alpha <= 0:
            raise ValueError("alpha smoothing parameter must be positive")
        self.alpha = alpha
        self.min_token_len = min_token_len
        self._class_doc_counts: Counter[str] = Counter()
        self._class_token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._class_total_tokens: Counter[str] = Counter()
        self._vocab: set[str] = set()
        self._total_docs: int = 0

    @property
    def classes(self) -> list[str]:
        """Return sorted list of trained taxonomy labels."""
        return sorted(self._class_doc_counts.keys())

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> TaxonomyClassifier:
        """Train the classifier on labeled documents."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("training dataset must not be empty")

        for text, label in zip(texts, labels):
            tokens = tokenize_terms(text, min_len=self.min_token_len)
            self._class_doc_counts[label] += 1
            self._total_docs += 1
            self._class_token_counts[label].update(tokens)
            self._class_total_tokens[label] += len(tokens)
            self._vocab.update(tokens)
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        """Return posterior probabilities across all trained taxonomy labels."""
        if self._total_docs == 0:
            raise RuntimeError("TaxonomyClassifier must be fitted before prediction")
        tokens = tokenize_terms(text, min_len=self.min_token_len)
        vocab_size = max(len(self._vocab), 1)

        log_scores: dict[str, float] = {}
        for label in self.classes:
            prior = math.log(self._class_doc_counts[label] / self._total_docs)
            denom = self._class_total_tokens[label] + self.alpha * vocab_size
            tok_counts = self._class_token_counts[label]
            score = prior
            for tok in tokens:
                score += math.log((tok_counts[tok] + self.alpha) / denom)
            log_scores[label] = score

        max_log = max(log_scores.values())
        exp_scores = {lbl: math.exp(val - max_log) for lbl, val in log_scores.items()}
        total = sum(exp_scores.values()) or 1.0
        return {lbl: round(val / total, 6) for lbl, val in exp_scores.items()}

    def predict(self, text: str) -> ClassificationResult:
        """Classify `text` into the highest-probability taxonomy label."""
        probs = self.predict_proba(text)
        best_label = max(probs, key=probs.__getitem__)
        return ClassificationResult(
            label=best_label,
            confidence=probs[best_label],
            probabilities=probs,
            taxonomy_path=[part.strip() for part in best_label.split("/") if part.strip()],
        )

    def predict_top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """Return the top-k `(label, probability)` pairs sorted descending."""
        probs = self.predict_proba(text)
        return sorted(probs.items(), key=lambda item: item[1], reverse=True)[: max(0, k)]

    def predict_hierarchy(self, text: str) -> dict[str, float]:
        """Aggregate leaf label probabilities into ancestor taxonomy nodes."""
        probs = self.predict_proba(text)
        rolled: dict[str, float] = defaultdict(float)
        for label, prob in probs.items():
            parts = [p.strip() for p in label.split("/") if p.strip()]
            for depth in range(1, len(parts) + 1):
                prefix = "/".join(parts[:depth])
                rolled[prefix] += prob
        return {node: round(score, 6) for node, score in sorted(rolled.items())}

    def top_features(self, label: str, n: int = 10) -> list[tuple[str, float]]:
        """Return the highest-likelihood indicator terms for `label`."""
        if label not in self._class_doc_counts:
            raise KeyError(f"Unknown taxonomy label: {label}")
        vocab_size = max(len(self._vocab), 1)
        denom = self._class_total_tokens[label] + self.alpha * vocab_size
        counts = self._class_token_counts[label]
        scored = [
            (tok, round((counts[tok] + self.alpha) / denom, 6))
            for tok in counts
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(0, n)]

    def to_dict(self) -> dict[str, Any]:
        """Serialize learned statistics into a JSON-compatible dictionary."""
        return {
            "alpha": self.alpha,
            "min_token_len": self.min_token_len,
            "total_docs": self._total_docs,
            "class_doc_counts": dict(self._class_doc_counts),
            "class_total_tokens": dict(self._class_total_tokens),
            "class_token_counts": {k: dict(v) for k, v in self._class_token_counts.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TaxonomyClassifier:
        """Restore a classifier from a dictionary produced by `to_dict()`."""
        model = cls(
            alpha=float(payload["alpha"]),
            min_token_len=int(payload["min_token_len"]),
        )
        model._total_docs = int(payload["total_docs"])
        model._class_doc_counts = Counter(payload["class_doc_counts"])
        model._class_total_tokens = Counter(payload["class_total_tokens"])
        for label, counts in payload["class_token_counts"].items():
            model._class_token_counts[label] = Counter(counts)
            model._vocab.update(counts.keys())
        return model
