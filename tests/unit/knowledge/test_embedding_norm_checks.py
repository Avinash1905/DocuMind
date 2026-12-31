"""Unit tests for embedding L2 normalization and cosine similarity invariants."""

from __future__ import annotations

import importlib
import math

import pytest


def l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def normalize_l2(vec: list[float]) -> list[float]:
    if not vec:
        raise ValueError("vector must be non-empty")
    norm = l2_norm(vec)
    if norm == 0.0:
        raise ValueError("cannot normalize zero vector")
    return [x / norm for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions must match")
    if not a:
        raise ValueError("vectors must be non-empty")
    na = l2_norm(a)
    nb = l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    raw = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return max(-1.0, min(1.0, raw))


def test_documind_embeddings_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.embeddings")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.embeddings not installed in this environment")
    assert mod.__name__ == "documind.knowledge.embeddings"


def test_normalized_vector_has_unit_length() -> None:
    unit = normalize_l2([3.0, 4.0, 0.0])
    assert unit == pytest.approx([0.6, 0.8, 0.0], abs=1e-9)
    assert l2_norm(unit) == pytest.approx(1.0, abs=1e-9)


def test_zero_and_empty_vectors_rejected_on_normalize() -> None:
    with pytest.raises(ValueError, match="zero"):
        normalize_l2([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-empty"):
        normalize_l2([])


def test_cosine_similarity_bounds_and_special_cases() -> None:
    assert cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 5.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_similarity_symmetry_and_scale_invariance() -> None:
    a = [1.5, -2.0, 3.25]
    b = [-0.5, 4.0, 1.75]
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(b, a))
    assert cosine_similarity([x * 7.0 for x in a], b) == pytest.approx(cosine_similarity(a, b))


def test_dimension_mismatch_raises_value_error() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_cosine_handles_large_float_components_within_bounds() -> None:
    sim = cosine_similarity([1e10, 1e10], [1e10, 1e10])
    assert -1.0 <= sim <= 1.0
    assert sim == pytest.approx(1.0)
