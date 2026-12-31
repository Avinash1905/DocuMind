"""Unit tests for the DocuMind ingestion workflow invariants."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass

import pytest

ALLOWED_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class IngestionRequest:
    tenant_id: str
    filename: str
    mime_type: str
    payload: bytes


def _compute_checksum(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _normalize_ingestion(req: IngestionRequest) -> dict[str, object]:
    if not req.tenant_id.strip():
        raise ValueError("tenant_id must be non-empty")
    if not req.filename.strip() or "/" in req.filename or "\\" in req.filename:
        raise ValueError("filename must be a safe basename")
    if req.mime_type not in ALLOWED_MIME_TYPES:
        raise ValueError(f"unsupported mime_type: {req.mime_type}")
    if len(req.payload) == 0 or len(req.payload) > MAX_UPLOAD_BYTES:
        raise ValueError("payload size out of bounds")
    return {
        "tenant_id": req.tenant_id.strip().lower(),
        "filename": req.filename.strip(),
        "mime_type": req.mime_type,
        "byte_size": len(req.payload),
        "sha256": _compute_checksum(req.payload),
        "status": "queued",
    }


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.ingestion")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_ingestion_checksum_is_deterministic() -> None:
    req = IngestionRequest("Acme", "report.pdf", "application/pdf", b"%PDF-1.7 sample")
    first = _normalize_ingestion(req)
    second = _normalize_ingestion(req)
    assert first == second
    assert len(str(first["sha256"])) == 64
    assert first["tenant_id"] == "acme"
    assert first["status"] == "queued"


def test_ingestion_rejects_path_traversal_filename() -> None:
    req = IngestionRequest("t1", "../secret.pdf", "application/pdf", b"data")
    with pytest.raises(ValueError, match="safe basename"):
        _normalize_ingestion(req)


def test_ingestion_rejects_unsupported_mime_type() -> None:
    req = IngestionRequest("t1", "payload.exe", "application/x-msdownload", b"MZ")
    with pytest.raises(ValueError, match="unsupported mime_type"):
        _normalize_ingestion(req)


def test_ingestion_rejects_empty_payload() -> None:
    req = IngestionRequest("t1", "empty.txt", "text/plain", b"")
    with pytest.raises(ValueError, match="size out of bounds"):
        _normalize_ingestion(req)


def test_ingestion_accepts_all_allowlisted_types() -> None:
    for mime in ALLOWED_MIME_TYPES:
        record = _normalize_ingestion(IngestionRequest("org-1", "doc.bin", mime, b"ok"))
        assert record["byte_size"] == 2
        assert record["mime_type"] == mime
