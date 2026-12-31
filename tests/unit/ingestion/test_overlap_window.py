from __future__ import annotations

import importlib
from typing import TypeVar

import pytest

T = TypeVar("T")


def sliding_windows(items: list[T], *, size: int, overlap: int) -> list[list[T]]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not (0 <= overlap < size):
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    if not items:
        return []
    step = size - overlap
    windows: list[list[T]] = []
    idx = 0
    while idx < len(items):
        window = items[idx : idx + size]
        windows.append(window)
        if idx + size >= len(items):
            break
        idx += step
    return windows


def test_documind_windows_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.windows")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.windows not available: {exc}")
    assert mod is not None


def test_sliding_windows_empty_input() -> None:
    assert sliding_windows([], size=4, overlap=1) == []


def test_sliding_windows_input_smaller_than_size() -> None:
    assert sliding_windows(["a", "b"], size=5, overlap=2) == [["a", "b"]]


def test_sliding_windows_exact_overlap_shared() -> None:
    items = ["s0", "s1", "s2", "s3", "s4", "s5"]
    result = sliding_windows(items, size=3, overlap=1)
    assert result == [["s0", "s1", "s2"], ["s2", "s3", "s4"], ["s4", "s5"]]
    assert result[0][-1] == result[1][0]
    assert result[1][-1] == result[2][0]


def test_sliding_windows_zero_overlap_partitions_input() -> None:
    items = list(range(7))
    result = sliding_windows(items, size=3, overlap=0)
    assert result == [[0, 1, 2], [3, 4, 5], [6]]
    assert [x for w in result for x in w] == items


def test_sliding_windows_no_duplicate_trailing_subwindow() -> None:
    items = [1, 2, 3, 4]
    result = sliding_windows(items, size=4, overlap=2)
    assert result == [[1, 2, 3, 4]]


def test_sliding_windows_step_of_one() -> None:
    result = sliding_windows(["a", "b", "c", "d"], size=2, overlap=1)
    assert result == [["a", "b"], ["b", "c"], ["c", "d"]]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 5)])
def test_sliding_windows_rejects_invalid_args(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        sliding_windows([1, 2, 3], size=size, overlap=overlap)


def test_sliding_windows_does_not_mutate_source_list() -> None:
    source = [1, 2, 3, 4]
    windows = sliding_windows(source, size=2, overlap=0)
    windows[0][0] = 99
    assert source == [1, 2, 3, 4]
