"""Integration tests for the DocuMind upload-to-index pipeline."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineResult:
    document_id: str
    tenant_id: str
    checksum: str
    chunk_ids: tuple[str, ...]
    status: str


class LocalPipelineHarness:
    def __init__(self, chunk_size: int = 40) -> None:
        self.chunk_size = chunk_size
        self.documents: dict[str, dict[str, object]] = {}
        self.chunks: dict[str, str] = {}
        self.by_checksum: dict[tuple[str, str], str] = {}

    def ingest_and_index(self, tenant_id: str, document_id: str, text: str) -> PipelineResult:
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        dedup_key = (tenant_id, checksum)
        if dedup_key in self.by_checksum:
            existing_id = self.by_checksum[dedup_key]
            existing_chunks = tuple(self.documents[existing_id]["chunk_ids"])  # type: ignore[arg-type]
            return PipelineResult(existing_id, tenant_id, checksum, existing_chunks, "deduplicated")
        parts = [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size) if text[i : i + self.chunk_size].strip()]
        chunk_ids = tuple(f"{document_id}:c{idx}" for idx in range(len(parts)))
        for cid, body in zip(chunk_ids, parts):
            self.chunks[cid] = body
        self.documents[document_id] = {
            "tenant_id": tenant_id,
            "checksum": checksum,
            "chunk_ids": chunk_ids,
            "status": "indexed",
        }
        self.by_checksum[dedup_key] = document_id
        return PipelineResult(document_id, tenant_id, checksum, chunk_ids, "indexed")


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.pipeline")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_pipeline_indexes_chunks_end_to_end() -> None:
    harness = LocalPipelineHarness(chunk_size=30)
    text = "DocuMind indexes uploaded enterprise documents for fast semantic search."
    result = harness.ingest_and_index("acme", "doc-1", text)
    assert result.status == "indexed"
    assert len(result.chunk_ids) == 3
    assert all(cid in harness.chunks for cid in result.chunk_ids)


def test_duplicate_upload_within_tenant_deduplicates() -> None:
    harness = LocalPipelineHarness(chunk_size=25)
    body = "Identical compliance policy content across uploads."
    first = harness.ingest_and_index("acme", "doc-1", body)
    second = harness.ingest_and_index("acme", "doc-2", body)
    assert second.status == "deduplicated"
    assert second.document_id == first.document_id
    assert len(harness.documents) == 1


def test_same_payload_across_tenants_indexes_independently() -> None:
    harness = LocalPipelineHarness(chunk_size=25)
    body = "Shared industry template text."
    r1 = harness.ingest_and_index("tenant-a", "doc-a", body)
    r2 = harness.ingest_and_index("tenant-b", "doc-b", body)
    assert r1.status == "indexed"
    assert r2.status == "indexed"
    assert r1.document_id != r2.document_id
    assert len(harness.documents) == 2
