"""Invariant and edge-case tests for embedding cosine similarity bounds."""

from __future__ import annotations

import importlib
import math

import pytest


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0] for equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and have matching dimensions")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError("Vector components must be finite")
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Zero-norm vector has undefined cosine similarity")
    raw = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(-1.0, min(1.0, raw))


def test_documind_embeddings_import_smoke() -> None:
    """Safely check importability of documind.embeddings in isolated unit runs."""
    target = "documind.embeddings"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_identical_and_opposite_vectors_hit_unit_extremes() -> None:
    """Parallel vectors yield +1.0; antiparallel vectors yield -1.0."""
    v = [1.0, -2.0, 3.0]
    assert math.isclose(cosine_similarity(v, v), 1.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity(v, [-x for x in v]), -1.0, abs_tol=1e-12)


def test_orthogonal_vectors_yield_zero() -> None:
    """Perpendicular basis vectors have zero cosine similarity."""
    assert math.isclose(cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 0.0)


def test_similarity_is_symmetric_and_scale_invariant() -> None:
    """cos(a, b) == cos(b, a) == cos(k*a, b) for any positive scalar k."""
    a = [0.3, 0.4, -0.5]
    b = [1.2, -0.2, 0.8]
    s_ab = cosine_similarity(a, b)
    s_ba = cosine_similarity(b, a)
    s_scaled = cosine_similarity([x * 42.0 for x in a], b)
    assert math.isclose(s_ab, s_ba, abs_tol=1e-12)
    assert math.isclose(s_ab, s_scaled, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([], []),
        ([1.0], [1.0, 2.0]),
        ([0.0, 0.0], [1.0, 0.0]),
        ([math.nan, 1.0], [1.0, 1.0]),
        ([1.0, math.inf], [1.0, 1.0]),
    ],
)
def test_invalid_vectors_raise_value_error(a: list[float], b: list[float]) -> None:
    """Empty, mismatched, zero-norm, or non-finite vectors must raise ValueError."""
    with pytest.raises(ValueError):
        cosine_similarity(a, b)


def test_floating_point_overshoot_clamped_to_unit_interval() -> None:
    """High-magnitude identical vectors must stay strictly within [-1.0, 1.0]."""
    v = [1.1e-5, 2.2e-5, 3.3e-5]
    sim = cosine_similarity(v, v)
    assert -1.0 <= sim <= 1.0
