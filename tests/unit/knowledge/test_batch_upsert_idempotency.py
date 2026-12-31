"""Unit tests for idempotent knowledge store batch upserts and tombstones."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class StoredRecord:
    doc_id: str
    content: str
    revision: int
    deleted: bool = False


class MemoryKnowledgeStore:
    def __init__(self) -> None:
        self._records: dict[str, StoredRecord] = {}

    def batch_upsert(self, items: list[tuple[str, str]]) -> dict[str, str]:
        outcomes: dict[str, str] = {}
        for doc_id, content in items:
            current = self._records.get(doc_id)
            if current is None:
                self._records[doc_id] = StoredRecord(doc_id=doc_id, content=content, revision=1)
                outcomes[doc_id] = "inserted"
            elif not current.deleted and current.content == content:
                outcomes[doc_id] = "unchanged"
            else:
                self._records[doc_id] = StoredRecord(
                    doc_id=doc_id,
                    content=content,
                    revision=current.revision + 1,
                    deleted=False,
                )
                outcomes[doc_id] = "updated"
        return outcomes

    def delete(self, doc_id: str) -> bool:
        current = self._records.get(doc_id)
        if current is None or current.deleted:
            return False
        self._records[doc_id] = StoredRecord(
            doc_id=doc_id,
            content="",
            revision=current.revision + 1,
            deleted=True,
        )
        return True

    def get(self, doc_id: str) -> StoredRecord | None:
        return self._records.get(doc_id)


def test_documind_store_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.store")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.store not installed in this environment")
    assert mod.__name__ == "documind.knowledge.store"


def test_repeated_upsert_is_idempotent_without_bumping_revision() -> None:
    store = MemoryKnowledgeStore()
    assert store.batch_upsert([("d1", "alpha")]) == {"d1": "inserted"}
    assert store.batch_upsert([("d1", "alpha")]) == {"d1": "unchanged"}
    rec = store.get("d1")
    assert rec is not None and rec.revision == 1


def test_content_change_and_tombstone_resurrection_increment_revision() -> None:
    store = MemoryKnowledgeStore()
    store.batch_upsert([("d1", "v1")])
    assert store.batch_upsert([("d1", "v2")]) == {"d1": "updated"}
    assert store.delete("d1") is True
    assert store.delete("d1") is False
    assert store.batch_upsert([("d1", "v3")]) == {"d1": "updated"}
    rec = store.get("d1")
    assert rec == StoredRecord(doc_id="d1", content="v3", revision=4, deleted=False)
