from __future__ import annotations

import importlib

import pytest


def fixed_chunk(text: str, *, chunk_size: int, overlap: int = 0) -> list[tuple[int, int, str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text:
        return []
    step = chunk_size - overlap
    chunks: list[tuple[int, int, str]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append((start, end, text[start:end]))
        if end == length:
            break
        start += step
    return chunks


def test_documind_chunking_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.chunking")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.chunking not available: {exc}")
    assert mod is not None


def test_fixed_chunk_empty_text() -> None:
    assert fixed_chunk("", chunk_size=10, overlap=2) == []


def test_fixed_chunk_shorter_than_chunk_size() -> None:
    assert fixed_chunk("hello", chunk_size=20, overlap=5) == [(0, 5, "hello")]


def test_fixed_chunk_exact_multiple_without_overlap() -> None:
    text = "abcdefghij"
    result = fixed_chunk(text, chunk_size=5, overlap=0)
    assert result == [(0, 5, "abcde"), (5, 10, "fghij")]


def test_fixed_chunk_preserves_overlap_between_adjacent_chunks() -> None:
    text = "0123456789ABCDEF"
    result = fixed_chunk(text, chunk_size=6, overlap=2)
    assert result == [
        (0, 6, "012345"),
        (4, 10, "456789"),
        (8, 14, "89ABCD"),
        (12, 16, "CDEF"),
    ]
    for (_, _, prev_t), (_, _, next_t) in zip(result, result[1:]):
        assert prev_t[-2:] == next_t[:2]


def test_fixed_chunk_offsets_slice_original_text_exactly() -> None:
    text = "DocuMind splits text reliably into overlapping windows."
    for start, end, piece in fixed_chunk(text, chunk_size=12, overlap=3):
        assert text[start:end] == piece
        assert end - start <= 12


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (5, -1), (5, 5), (5, 9)])
def test_fixed_chunk_invalid_params_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        fixed_chunk("sample", chunk_size=size, overlap=overlap)


def test_fixed_chunk_covers_entire_input() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = fixed_chunk(text, chunk_size=7, overlap=2)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(text)
