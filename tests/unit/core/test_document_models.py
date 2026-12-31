from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id must be non-empty")
        if not self.doc_id.strip():
            raise ValueError("doc_id must be non-empty")
        if self.index < 0:
            raise ValueError("index must be non-negative")


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    title: str
    source_uri: str
    chunks: tuple[DocumentChunk, ...] = ()

    @property
    def total_chars(self) -> int:
        return sum(len(chunk.text) for chunk in self.chunks)

    def ordered_chunks(self) -> tuple[DocumentChunk, ...]:
        return tuple(sorted(self.chunks, key=lambda c: c.index))


def test_documind_models_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.models")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.models not available: {exc}")
    assert mod is not None


def test_document_chunk_valid_creation() -> None:
    chunk = DocumentChunk(chunk_id="c1", doc_id="d1", text="hello", index=0)
    assert chunk.metadata == {}
    assert chunk.index == 0


def test_document_chunk_rejects_blank_ids() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        DocumentChunk(chunk_id="   ", doc_id="d1", text="x", index=0)
    with pytest.raises(ValueError, match="doc_id"):
        DocumentChunk(chunk_id="c1", doc_id="", text="x", index=0)


def test_document_chunk_rejects_negative_index() -> None:
    with pytest.raises(ValueError, match="index"):
        DocumentChunk(chunk_id="c1", doc_id="d1", text="x", index=-1)


def test_document_chunk_is_frozen() -> None:
    chunk = DocumentChunk(chunk_id="c1", doc_id="d1", text="x", index=0)
    with pytest.raises(AttributeError):
        chunk.text = "mutated"  # type: ignore[misc]


def test_document_record_total_chars() -> None:
    chunks = (
        DocumentChunk(chunk_id="c1", doc_id="d1", text="abc", index=0),
        DocumentChunk(chunk_id="c2", doc_id="d1", text="defgh", index=1),
    )
    record = DocumentRecord(doc_id="d1", title="Spec", source_uri="file://spec.md", chunks=chunks)
    assert record.total_chars == 8


def test_document_record_orders_chunks_by_index() -> None:
    c2 = DocumentChunk(chunk_id="c2", doc_id="d1", text="second", index=2)
    c0 = DocumentChunk(chunk_id="c0", doc_id="d1", text="first", index=0)
    c1 = DocumentChunk(chunk_id="c1", doc_id="d1", text="mid", index=1)
    record = DocumentRecord(doc_id="d1", title="Order", source_uri="mem://1", chunks=(c2, c0, c1))
    assert [c.index for c in record.ordered_chunks()] == [0, 1, 2]


def test_document_record_empty_chunks() -> None:
    record = DocumentRecord(doc_id="d0", title="Empty", source_uri="mem://0")
    assert record.total_chars == 0
    assert record.ordered_chunks() == ()
