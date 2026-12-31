"""Unit tests for BM25 lexical scoring invariants and edge cases."""

from __future__ import annotations

import importlib
import math
from collections import Counter

import pytest


def bm25_scores(
    docs: list[list[str]],
    query: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    if not docs or not query:
        return [0.0 for _ in docs]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / n_docs
    if avgdl == 0:
        return [0.0 for _ in docs]
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for doc in docs:
        counts = Counter(doc)
        tfs.append(counts)
        for term in counts:
            df[term] += 1
    unique_query = list(dict.fromkeys(query))
    scores: list[float] = []
    for doc, counts in zip(docs, tfs):
        dl = len(doc)
        total = 0.0
        for term in unique_query:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            total += idf * (tf * (k1 + 1.0)) / denom
        scores.append(total)
    return scores


def test_documind_lexical_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.lexical")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.lexical not installed in this environment")
    assert mod.__name__ == "documind.knowledge.lexical"


def test_rare_term_scores_higher_than_common_term() -> None:
    docs = [["alpha", "beta"], ["alpha", "gamma"], ["alpha", "delta"]]
    rare = bm25_scores(docs, ["beta"])[0]
    common = bm25_scores(docs, ["alpha"])[0]
    assert rare > common > 0.0


def test_term_frequency_shows_diminishing_returns() -> None:
    docs = [["x"], ["x", "x"], ["x", "x", "x", "x"]]
    scores = bm25_scores(docs, ["x"], b=0.0)
    gain_1 = scores[1] - scores[0]
    gain_2 = scores[2] - scores[1]
    assert scores[0] < scores[1] < scores[2]
    assert gain_2 < gain_1


def test_shorter_document_beats_longer_padded_document() -> None:
    docs = [["needle"], ["needle", "pad", "pad", "pad", "pad", "pad"]]
    scores = bm25_scores(docs, ["needle"], b=0.75)
    assert scores[0] > scores[1]


def test_empty_query_or_corpus_returns_zero_scores() -> None:
    assert bm25_scores([["a", "b"], ["c"]], []) == [0.0, 0.0]
    assert bm25_scores([], ["a"]) == []
    assert bm25_scores([[], []], ["a"]) == [0.0, 0.0]


def test_scores_are_always_non_negative() -> None:
    docs = [["documind", "search"], ["documind", "parse"], ["other"]]
    scores = bm25_scores(docs, ["documind", "unknown"])
    assert all(s >= 0.0 for s in scores)
    assert scores[2] == 0.0
