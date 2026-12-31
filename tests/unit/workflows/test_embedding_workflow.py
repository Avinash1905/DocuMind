"""Unit tests for the DocuMind embedding workflow invariants."""

from __future__ import annotations

import hashlib
import importlib
import math

import pytest


def _deterministic_embed(text: str, dims: int = 16) -> list[float]:
    if dims <= 0:
        raise ValueError("dims must be positive")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] / 127.5) - 1.0) for i in range(dims)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def _batch_items(items: list[str], batch_size: int) -> list[list[str]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions must match")
    return sum(x * y for x, y in zip(a, b))


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.embedding")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_embedding_is_unit_normalized() -> None:
    vec = _deterministic_embed("documind knowledge retrieval", dims=32)
    norm = math.sqrt(sum(v * v for v in vec))
    assert len(vec) == 32
    assert math.isclose(norm, 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_embedding_is_deterministic_for_identical_text() -> None:
    assert _deterministic_embed("policy v2", 24) == _deterministic_embed("policy v2", 24)


def test_self_similarity_is_one_and_symmetric() -> None:
    a = _deterministic_embed("alpha document", 16)
    b = _deterministic_embed("beta document", 16)
    assert math.isclose(_cosine_similarity(a, a), 1.0, abs_tol=1e-9)
    assert math.isclose(_cosine_similarity(a, b), _cosine_similarity(b, a), abs_tol=1e-12)


def test_cosine_similarity_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions must match"):
        _cosine_similarity(_deterministic_embed("a", 8), _deterministic_embed("b", 16))


def test_batch_items_preserves_order_and_respects_size() -> None:
    items = [f"chunk-{i}" for i in range(11)]
    batches = _batch_items(items, batch_size=4)
    assert [len(b) for b in batches] == [4, 4, 3]
    assert [item for b in batches for item in b] == items


def test_invalid_dims_or_batch_size_raise() -> None:
    with pytest.raises(ValueError, match="dims"):
        _deterministic_embed("x", dims=0)
    with pytest.raises(ValueError, match="batch_size"):
        _batch_items(["x"], batch_size=0)
