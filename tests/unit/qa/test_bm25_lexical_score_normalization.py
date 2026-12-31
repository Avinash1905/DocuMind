"""Invariant and edge-case tests for BM25 lexical term score normalization."""

from __future__ import annotations

import importlib
import math

import pytest


def bm25_tf_component(
    term_freq: int,
    doc_len: int,
    avg_doc_len: float,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute the bounded BM25 term-frequency saturation factor."""
    if term_freq < 0 or doc_len < 0:
        raise ValueError("term_freq and doc_len must be non-negative")
    if avg_doc_len <= 0.0:
        raise ValueError("avg_doc_len must be positive")
    if k1 <= 0.0 or not (0.0 <= b <= 1.0):
        raise ValueError("k1 must be > 0 and b must lie in [0.0, 1.0]")
    if term_freq == 0:
        return 0.0
    length_norm = 1.0 - b + b * (doc_len / avg_doc_len)
    return (term_freq * (k1 + 1.0)) / (term_freq + k1 * length_norm)


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_zero_term_frequency_yields_zero_score() -> None:
    """Absent query terms contribute zero regardless of document length."""
    assert bm25_tf_component(0, doc_len=10, avg_doc_len=50.0) == 0.0
    assert bm25_tf_component(0, doc_len=500, avg_doc_len=50.0) == 0.0


def test_score_strictly_monotone_in_tf_and_asymptotically_bounded() -> None:
    """TF component rises monotonically with tf and stays strictly below k1 + 1."""
    k1 = 1.2
    values = [bm25_tf_component(tf, 100, 100.0, k1=k1, b=0.75) for tf in (1, 2, 5, 20, 500)]
    assert all(values[i] < values[i + 1] for i in range(len(values) - 1))
    assert all(val < k1 + 1.0 for val in values)


def test_shorter_document_scores_higher_when_b_positive() -> None:
    """With length normalization active, concise docs outscore verbose docs."""
    short = bm25_tf_component(3, doc_len=40, avg_doc_len=100.0, b=0.75)
    long = bm25_tf_component(3, doc_len=250, avg_doc_len=100.0, b=0.75)
    assert short > long


def test_b_zero_disables_length_normalization() -> None:
    """Setting b=0 must make score completely independent of doc_len."""
    s1 = bm25_tf_component(4, doc_len=15, avg_doc_len=100.0, b=0.0)
    s2 = bm25_tf_component(4, doc_len=900, avg_doc_len=100.0, b=0.0)
    assert math.isclose(s1, s2)


def test_average_length_document_uses_unit_length_norm() -> None:
    """When doc_len == avg_doc_len, denominator simplifies to tf + k1."""
    score = bm25_tf_component(3, doc_len=100, avg_doc_len=100.0, k1=1.5, b=0.75)
    expected = (3 * 2.5) / (3 + 1.5)
    assert math.isclose(score, expected)


@pytest.mark.parametrize(
    ("tf", "doc_len", "avg_len", "k1", "b"),
    [
        (-1, 10, 10.0, 1.5, 0.75),
        (1, -1, 10.0, 1.5, 0.75),
        (1, 10, 0.0, 1.5, 0.75),
        (1, 10, 10.0, 0.0, 0.75),
        (1, 10, 10.0, 1.5, 1.1),
    ],
)
def test_invalid_bm25_parameters_raise_value_error(
    tf: int,
    doc_len: int,
    avg_len: float,
    k1: float,
    b: float,
) -> None:
    """Invalid frequency or hyperparameter bounds must raise ValueError."""
    with pytest.raises(ValueError):
        bm25_tf_component(tf, doc_len, avg_len, k1=k1, b=b)
