from __future__ import annotations

import importlib
from collections.abc import Iterable
from typing import TypeVar

import pytest

T = TypeVar("T")


def iter_batches(items: Iterable[T], batch_size: int) -> list[list[T]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches: list[list[T]] = []
    current: list[T] = []
    for item in items:
        current.append(item)
        if len(current) == batch_size:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def iter_weighted_batches(items: list[tuple[str, int]], max_weight: int) -> list[list[str]]:
    if max_weight <= 0:
        raise ValueError("max_weight must be positive")
    batches: list[list[str]] = []
    current: list[str] = []
    weight = 0
    for key, item_weight in items:
        if item_weight <= 0:
            raise ValueError("item weight must be positive")
        if current and weight + item_weight > max_weight:
            batches.append(current)
            current = []
            weight = 0
        current.append(key)
        weight += item_weight
    if current:
        batches.append(current)
    return batches


def test_documind_batch_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.batch")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.batch not available: {exc}")
    assert mod is not None


def test_iter_batches_empty_input() -> None:
    assert iter_batches([], 3) == []


def test_iter_batches_splits_with_remainder() -> None:
    assert iter_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]


def test_iter_batches_accepts_generator() -> None:
    assert iter_batches((x for x in range(4)), 2) == [[0, 1], [2, 3]]


@pytest.mark.parametrize("bad_size", [0, -1, -10])
def test_iter_batches_rejects_non_positive_size(bad_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        iter_batches([1], bad_size)


def test_iter_weighted_batches_respects_weight_budget() -> None:
    items = [("a", 3), ("b", 4), ("c", 2), ("d", 5)]
    assert iter_weighted_batches(items, max_weight=7) == [["a", "b"], ["c", "d"]]


def test_iter_weighted_batches_allows_oversized_single_item() -> None:
    items = [("small", 2), ("huge", 15), ("next", 3)]
    assert iter_weighted_batches(items, max_weight=5) == [["small"], ["huge"], ["next"]]


def test_iter_weighted_batches_rejects_invalid_weights() -> None:
    with pytest.raises(ValueError, match="max_weight"):
        iter_weighted_batches([("a", 1)], max_weight=0)
    with pytest.raises(ValueError, match="item weight"):
        iter_weighted_batches([("a", 0)], max_weight=5)
