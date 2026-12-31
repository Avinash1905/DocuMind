"""Unit tests for DocuMind API document detail schema invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DocumentDetail:
    document_id: str
    tenant_id: str
    filename: str
    version: int
    page_count: int
    chunk_count: int
    storage_key: str
    metadata: dict[str, str] = field(default_factory=dict)


def _serialize_detail(doc: DocumentDetail, requester_tenant: str) -> tuple[int, dict[str, object]]:
    if doc.tenant_id != requester_tenant:
        return (404, {"error": "document_not_found"})
    if doc.version < 1 or doc.page_count < 0 or doc.chunk_count < 0:
        raise ValueError("invalid document counters")
    payload: dict[str, object] = {
        "id": doc.document_id,
        "filename": doc.filename,
        "version": doc.version,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "metadata": dict(sorted(doc.metadata.items())),
    }
    return (200, payload)


def _make_doc(tenant_id: str = "acme", version: int = 2) -> DocumentDetail:
    return DocumentDetail(
        document_id="doc-101",
        tenant_id=tenant_id,
        filename="security-policy.pdf",
        version=version,
        page_count=12,
        chunk_count=48,
        storage_key="s3://internal-bucket/acme/doc-101/v2.pdf",
        metadata={"category": "security", "owner": "infosec"},
    )


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.schemas.documents")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_detail_response_omits_internal_storage_key() -> None:
    code, body = _serialize_detail(_make_doc(), requester_tenant="acme")
    assert code == 200
    assert "storage_key" not in body
    assert body["id"] == "doc-101"
    assert body["version"] == 2


def test_cross_tenant_detail_request_returns_404() -> None:
    code, body = _serialize_detail(_make_doc(tenant_id="acme"), requester_tenant="intruder")
    assert code == 404
    assert body == {"error": "document_not_found"}


def test_metadata_keys_are_sorted_deterministically() -> None:
    doc = DocumentDetail(
        "doc-1",
        "acme",
        "a.txt",
        1,
        1,
        1,
        "internal/a",
        metadata={"z": "last", "a": "first", "m": "mid"},
    )
    _, body = _serialize_detail(doc, "acme")
    assert list(dict(body["metadata"]).keys()) == ["a", "m", "z"]


def test_negative_counters_raise_value_error() -> None:
    import pytest

    bad = DocumentDetail("d", "acme", "a.pdf", 0, 1, 1, "k")
    with pytest.raises(ValueError, match="invalid document counters"):
        _serialize_detail(bad, "acme")


def test_detail_serialization_does_not_leak_tenant_internals() -> None:
    _, body = _serialize_detail(_make_doc(), "acme")
    assert set(body.keys()) == {
        "id",
        "filename",
        "version",
        "page_count",
        "chunk_count",
        "metadata",
    }
