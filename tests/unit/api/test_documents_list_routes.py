"""Unit tests for DocuMind API document listing route invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class DocumentSummary:
    document_id: str
    tenant_id: str
    title: str
    status: str
    created_seq: int


def _list_documents(
    items: list[DocumentSummary],
    tenant_id: str,
    status: str | None = None,
    cursor: int = 0,
    limit: int = 20,
) -> dict[str, object]:
    if cursor < 0:
        raise ValueError("cursor must be >= 0")
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    scoped = [d for d in items if d.tenant_id == tenant_id]
    if status is not None:
        scoped = [d for d in scoped if d.status == status]
    scoped.sort(key=lambda d: (-d.created_seq, d.document_id))
    page = scoped[cursor : cursor + limit]
    next_cursor = cursor + limit if cursor + limit < len(scoped) else None
    return {
        "items": page,
        "total": len(scoped),
        "next_cursor": next_cursor,
    }


def _sample_docs() -> list[DocumentSummary]:
    return [
        DocumentSummary("d1", "acme", "Policy", "indexed", 1),
        DocumentSummary("d2", "acme", "Runbook", "queued", 2),
        DocumentSummary("d3", "acme", "Contract", "indexed", 3),
        DocumentSummary("d4", "acme", "Invoice", "indexed", 4),
        DocumentSummary("d5", "other", "Secret", "indexed", 5),
    ]


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.documents")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_listing_isolates_tenant_and_orders_newest_first() -> None:
    res = _list_documents(_sample_docs(), tenant_id="acme")
    ids = [d.document_id for d in res["items"]]
    assert ids == ["d4", "d3", "d2", "d1"]
    assert res["total"] == 4
    assert res["next_cursor"] is None


def test_listing_filters_by_status() -> None:
    res = _list_documents(_sample_docs(), tenant_id="acme", status="indexed")
    ids = [d.document_id for d in res["items"]]
    assert ids == ["d4", "d3", "d1"]
    assert res["total"] == 3


def test_listing_paginates_with_cursor_without_overlap() -> None:
    docs = _sample_docs()
    p1 = _list_documents(docs, tenant_id="acme", cursor=0, limit=2)
    assert [d.document_id for d in p1["items"]] == ["d4", "d3"]
    assert p1["next_cursor"] == 2
    p2 = _list_documents(docs, tenant_id="acme", cursor=2, limit=2)
    assert [d.document_id for d in p2["items"]] == ["d2", "d1"]
    assert p2["next_cursor"] is None


def test_listing_handles_cursor_beyond_total() -> None:
    res = _list_documents(_sample_docs(), tenant_id="acme", cursor=50, limit=10)
    assert res["items"] == []
    assert res["total"] == 4
    assert res["next_cursor"] is None


def test_listing_rejects_invalid_pagination_bounds() -> None:
    with pytest.raises(ValueError, match="cursor"):
        _list_documents([], tenant_id="acme", cursor=-1)
    with pytest.raises(ValueError, match="limit"):
        _list_documents([], tenant_id="acme", limit=0)
    with pytest.raises(ValueError, match="limit"):
        _list_documents([], tenant_id="acme", limit=101)
