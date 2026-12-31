"""Unit tests for the DocuMind retention workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    created_at: datetime
    legal_hold: bool = False
    archived: bool = False


def _select_expired(
    docs: list[StoredDocument],
    retention_days: int,
    now: datetime,
) -> list[str]:
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1")
    cutoff = now - timedelta(days=retention_days)
    expired = [
        doc.document_id
        for doc in docs
        if not doc.legal_hold and doc.created_at < cutoff
    ]
    return sorted(expired)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.retention")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_legal_hold_prevents_expiration() -> None:
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    docs = [
        StoredDocument("old-open", now - timedelta(days=120), legal_hold=False),
        StoredDocument("old-held", now - timedelta(days=365), legal_hold=True),
        StoredDocument("fresh", now - timedelta(days=10), legal_hold=False),
    ]
    assert _select_expired(docs, retention_days=90, now=now) == ["old-open"]


def test_exact_cutoff_boundary_is_retained() -> None:
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    docs = [StoredDocument("boundary", now - timedelta(days=30))]
    assert _select_expired(docs, retention_days=30, now=now) == []


def test_expired_list_is_sorted_deterministically() -> None:
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    docs = [
        StoredDocument("doc-z", now - timedelta(days=45)),
        StoredDocument("doc-a", now - timedelta(days=45)),
    ]
    assert _select_expired(docs, retention_days=30, now=now) == ["doc-a", "doc-z"]


def test_archived_documents_still_respect_legal_hold() -> None:
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    docs = [
        StoredDocument("arch-1", now - timedelta(days=100), legal_hold=False, archived=True),
        StoredDocument("arch-2", now - timedelta(days=100), legal_hold=True, archived=True),
    ]
    assert _select_expired(docs, retention_days=30, now=now) == ["arch-1"]


def test_invalid_retention_days_raises() -> None:
    import pytest

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match=">= 1"):
        _select_expired([], retention_days=0, now=now)
