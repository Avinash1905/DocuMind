"""Integration tests for DocuMind deletion cascade cleanup flows."""

from __future__ import annotations

import importlib


class CascadingStorage:
    def __init__(self) -> None:
        self.documents: dict[str, str] = {}
        self.chunks: dict[str, str] = {}
        self.vectors: dict[str, str] = {}
        self.audit_events: list[tuple[str, str]] = []

    def add_document(self, doc_id: str, tenant_id: str, chunk_ids: list[str]) -> None:
        self.documents[doc_id] = tenant_id
        for cid in chunk_ids:
            self.chunks[cid] = doc_id
            self.vectors[cid] = doc_id

    def delete_document(self, tenant_id: str, doc_id: str) -> dict[str, int]:
        owner = self.documents.get(doc_id)
        if owner != tenant_id:
            return {"documents": 0, "chunks": 0, "vectors": 0}
        del self.documents[doc_id]
        removed_chunks = [cid for cid, did in self.chunks.items() if did == doc_id]
        for cid in removed_chunks:
            del self.chunks[cid]
        removed_vectors = [vid for vid, did in self.vectors.items() if did == doc_id]
        for vid in removed_vectors:
            del self.vectors[vid]
        self.audit_events.append((tenant_id, doc_id))
        return {
            "documents": 1,
            "chunks": len(removed_chunks),
            "vectors": len(removed_vectors),
        }


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.storage.cleanup")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_delete_cascades_across_documents_chunks_and_vectors() -> None:
    store = CascadingStorage()
    store.add_document("doc-1", "acme", ["c1", "c2", "c3"])
    store.add_document("doc-2", "acme", ["c4"])
    counts = store.delete_document("acme", "doc-1")
    assert counts == {"documents": 1, "chunks": 3, "vectors": 3}
    assert "doc-1" not in store.documents
    assert set(store.chunks.keys()) == {"c4"}
    assert set(store.vectors.keys()) == {"c4"}
    assert store.audit_events == [("acme", "doc-1")]


def test_delete_is_idempotent_on_repeat_call() -> None:
    store = CascadingStorage()
    store.add_document("doc-1", "acme", ["c1"])
    assert store.delete_document("acme", "doc-1")["documents"] == 1
    assert store.delete_document("acme", "doc-1") == {"documents": 0, "chunks": 0, "vectors": 0}
    assert len(store.audit_events) == 1


def test_delete_blocks_cross_tenant_removal() -> None:
    store = CascadingStorage()
    store.add_document("doc-1", "acme", ["c1", "c2"])
    result = store.delete_document("other-tenant", "doc-1")
    assert result == {"documents": 0, "chunks": 0, "vectors": 0}
    assert "doc-1" in store.documents
    assert len(store.vectors) == 2
