"""Unit tests for sliding-window chunking and overlap invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ChunkSpan:
    index: int
    start: int
    end: int
    text: str


def slice_chunks(text: str, size: int, overlap: int) -> list[ChunkSpan]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not (0 <= overlap < size):
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    if not text:
        return []
    step = size - overlap
    chunks: list[ChunkSpan] = []
    pos = 0
    idx = 0
    while pos < len(text):
        end = min(pos + size, len(text))
        chunks.append(ChunkSpan(index=idx, start=pos, end=end, text=text[pos:end]))
        if end == len(text):
            break
        pos += step
        idx += 1
    return chunks


def test_documind_chunking_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.chunking")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.chunking not installed in this environment")
    assert mod.__name__ == "documind.knowledge.chunking"


def test_zero_overlap_reconstructs_exact_text() -> None:
    source = "abcdefghijklmnopqrstuvwxyz"
    chunks = slice_chunks(source, size=7, overlap=0)
    assert "".join(c.text for c in chunks) == source
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for prev, curr in zip(chunks, chunks[1:]):
        assert prev.end == curr.start


def test_overlap_spans_share_exact_boundary() -> None:
    source = "0123456789" * 4
    chunks = slice_chunks(source, size=10, overlap=3)
    assert len(chunks) > 1
    for prev, curr in zip(chunks, chunks[1:]):
        shared = prev.end - curr.start
        assert shared == 3
        assert prev.text[-3:] == curr.text[:3]


def test_short_document_returns_single_chunk() -> None:
    chunks = slice_chunks("short", size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == ChunkSpan(index=0, start=0, end=5, text="short")


def test_empty_document_returns_no_chunks() -> None:
    assert slice_chunks("", size=16, overlap=4) == []


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 12)],
)
def test_invalid_window_parameters_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        slice_chunks("payload text", size=size, overlap=overlap)


def test_chunk_lengths_never_exceed_window_size() -> None:
    source = "DocuMind parsing pipeline invariant check. " * 12
    chunks = slice_chunks(source, size=32, overlap=8)
    assert all(0 < len(c.text) <= 32 for c in chunks)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(source)
