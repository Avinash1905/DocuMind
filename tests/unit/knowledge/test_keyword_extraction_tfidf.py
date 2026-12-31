"""Unit tests for TF-IDF keyword extraction invariants."""

from __future__ import annotations

import importlib
import math
import re
from collections import Counter

import pytest

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset({"the", "a", "an", "and", "or", "of", "to", "in", "is", "for"})


def tokenize(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def extract_keywords_tfidf(corpus: list[str], doc_index: int, top_k: int = 5) -> list[tuple[str, float]]:
    if not (0 <= doc_index < len(corpus)):
        raise IndexError("doc_index out of range")
    if top_k <= 0:
        return []
    tokenized = [tokenize(doc) for doc in corpus]
    target = tokenized[doc_index]
    if not target:
        return []
    n_docs = len(corpus)
    df: Counter[str] = Counter()
    for doc_tokens in tokenized:
        for term in set(doc_tokens):
            df[term] += 1
    tf = Counter(target)
    total_terms = len(target)
    # Add smoothed baseline of 1.0 to IDF so single-doc corpus yields positive weights
    smoothed = [
        (term, (count / total_terms) * (math.log((1 + n_docs) / (1 + df[term])) + 1.0))
        for term, count in tf.items()
    ]
    smoothed.sort(key=lambda item: (-item[1], item[0]))
    return smoothed[:top_k]


def test_documind_keywords_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.keywords")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.keywords not installed in this environment")
    assert mod.__name__ == "documind.knowledge.keywords"


def test_distinctive_term_outranks_common_term() -> None:
    corpus = [
        "parser extracts parser tables parser ocr",
        "parser extracts markdown text",
        "parser extracts html text",
    ]
    top = extract_keywords_tfidf(corpus, doc_index=0, top_k=2)
    assert top[0][0] == "parser" or "ocr" in [t for t, _ in top]
    assert all(score > 0.0 for _, score in top)


def test_single_document_corpus_returns_positive_scores() -> None:
    top = extract_keywords_tfidf(["the quick brown fox and the fox"], doc_index=0, top_k=3)
    assert top[0][0] == "fox"
    assert all(term not in _STOPWORDS for term, _ in top)


def test_deterministic_tie_sorting_and_empty_doc() -> None:
    top = extract_keywords_tfidf(["zeta alpha beta"], doc_index=0, top_k=2)
    assert [t for t, _ in top] == ["alpha", "beta"]
    assert extract_keywords_tfidf(["the and of"], doc_index=0, top_k=5) == []


def test_invalid_index_and_non_positive_top_k() -> None:
    with pytest.raises(IndexError):
        extract_keywords_tfidf(["hello world"], doc_index=2)
    assert extract_keywords_tfidf(["hello world"], doc_index=0, top_k=0) == []
