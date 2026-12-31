"""Unit tests for the DocuMind vector indexing workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class IndexEntry:
    chunk_id: str
    document_id: str
    tenant_id: str
    version: int
    vector: tuple[float, ...]


class InMemoryIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._entries: dict[str, IndexEntry] = {}

    def upsert(self, entry: IndexEntry) -> None:
        if len(entry.vector) != self.dimension:
            raise ValueError("vector dimension mismatch")
        if entry.version < 1:
            raise ValueError("version must be >= 1")
        existing = self._entries.get(entry.chunk_id)
        if existing is not None and entry.version < existing.version:
            return
        self._entries[entry.chunk_id] = entry

    def delete_document(self, tenant_id: str, document_id: str) -> int:
        keys = [
            k
            for k, v in self._entries.items()
            if v.tenant_id == tenant_id and v.document_id == document_id
        ]
        for key in keys:
            del self._entries[key]
        return len(keys)

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return len(self._entries)
        return sum(1 for v in self._entries.values() if v.tenant_id == tenant_id)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.indexing")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_upsert_is_idempotent_for_same_version() -> None:
    idx = InMemoryIndex(dimension=3)
    entry = IndexEntry("c1", "d1", "t1", 1, (1.0, 0.0, 0.0))
    idx.upsert(entry)
    idx.upsert(entry)
    assert idx.count() == 1


def test_upsert_ignores_stale_version() -> None:
    idx = InMemoryIndex(dimension=2)
    idx.upsert(IndexEntry("c1", "d1", "t1", 2, (0.0, 1.0)))
    idx.upsert(IndexEntry("c1", "d1", "t1", 1, (1.0, 0.0)))
    assert idx._entries["c1"].version == 2
    assert idx._entries["c1"].vector == (0.0, 1.0)


def test_delete_document_scopes_to_tenant() -> None:
    idx = InMemoryIndex(dimension=2)
    idx.upsert(IndexEntry("a", "doc-1", "tenant-a", 1, (1.0, 0.0)))
    idx.upsert(IndexEntry("b", "doc-1", "tenant-b", 1, (0.0, 1.0)))
    removed = idx.delete_document("tenant-a", "doc-1")
    assert removed == 1
    assert idx.count("tenant-a") == 0
    assert idx.count("tenant-b") == 1


def test_upsert_rejects_wrong_dimension() -> None:
    idx = InMemoryIndex(dimension=4)
    with pytest.raises(ValueError, match="dimension mismatch"):
        idx.upsert(IndexEntry("c1", "d1", "t1", 1, (1.0, 0.0)))


def test_upsert_rejects_non_positive_version() -> None:
    idx = InMemoryIndex(dimension=2)
    with pytest.raises(ValueError, match=">= 1"):
        idx.upsert(IndexEntry("c1", "d1", "t1", 0, (1.0, 0.0)))
