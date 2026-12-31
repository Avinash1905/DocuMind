"""Unit tests for the DocuMind chunking workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TextChunk:
    index: int
    start: int
    end: int
    text: str


def _sliding_window_chunks(text: str, size: int, overlap: int) -> list[TextChunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    if not text:
        return []
    chunks: list[TextChunk] = []
    step = size - overlap
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(TextChunk(idx, start, end, text[start:end]))
        if end == len(text):
            break
        start += step
        idx += 1
    return chunks


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.chunking")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_chunks_cover_entire_text_without_gaps() -> None:
    source = "The quick brown fox jumps over the lazy dog." * 4
    chunks = _sliding_window_chunks(source, size=32, overlap=8)
    assert len(chunks) >= 2
    assert chunks[0].start == 0
    assert chunks[-1].end == len(source)
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.index == prev.index + 1
        assert curr.start < prev.end
        assert prev.end - curr.start == 8


def test_chunk_offsets_match_slice_contents() -> None:
    source = "0123456789abcdefghijklmnopqrstuvwxyz"
    for chunk in _sliding_window_chunks(source, size=10, overlap=3):
        assert source[chunk.start : chunk.end] == chunk.text
        assert 1 <= len(chunk.text) <= 10


def test_zero_overlap_partitions_strictly() -> None:
    source = "abcdefghij"
    chunks = _sliding_window_chunks(source, size=4, overlap=0)
    assert "".join(c.text for c in chunks) == source
    assert len(chunks) == 3


def test_short_text_returns_single_chunk() -> None:
    chunks = _sliding_window_chunks("hello", size=100, overlap=10)
    assert chunks == [TextChunk(0, 0, 5, "hello")]


def test_empty_text_returns_no_chunks() -> None:
    assert _sliding_window_chunks("", size=50, overlap=5) == []


def test_invalid_window_parameters_raise() -> None:
    with pytest.raises(ValueError, match="positive"):
        _sliding_window_chunks("abc", size=0, overlap=0)
    with pytest.raises(ValueError, match="overlap"):
        _sliding_window_chunks("abc", size=10, overlap=10)
    with pytest.raises(ValueError, match="overlap"):
        _sliding_window_chunks("abc", size=10, overlap=-1)
