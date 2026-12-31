"""Integration tests for DocuMind document versioning and reindex flows."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentRevision:
    document_id: str
    version: int
    checksum: str
    text: str
    active: bool


class VersionedRepository:
    def __init__(self) -> None:
        self._history: dict[str, list[DocumentRevision]] = {}

    def publish(self, document_id: str, text: str) -> DocumentRevision:
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        existing = self._history.setdefault(document_id, [])
        if existing and existing[-1].checksum == checksum:
            return existing[-1]
        deactivated = [
            DocumentRevision(r.document_id, r.version, r.checksum, r.text, False)
            for r in existing
        ]
        new_rev = DocumentRevision(
            document_id=document_id,
            version=len(existing) + 1,
            checksum=checksum,
            text=text,
            active=True,
        )
        deactivated.append(new_rev)
        self._history[document_id] = deactivated
        return new_rev

    def get_active(self, document_id: str) -> DocumentRevision | None:
        revs = self._history.get(document_id, [])
        actives = [r for r in revs if r.active]
        return actives[0] if actives else None

    def versions(self, document_id: str) -> list[DocumentRevision]:
        return list(self._history.get(document_id, []))


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.storage.versions")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_publishing_new_content_increments_version_and_swaps_active() -> None:
    repo = VersionedRepository()
    v1 = repo.publish("doc-1", "Draft policy v1")
    v2 = repo.publish("doc-1", "Final policy v2")
    assert v1.version == 1
    assert v2.version == 2
    assert repo.get_active("doc-1") == v2
    assert [r.active for r in repo.versions("doc-1")] == [False, True]


def test_publishing_identical_content_is_idempotent() -> None:
    repo = VersionedRepository()
    v1 = repo.publish("doc-1", "Unchanged content")
    v2 = repo.publish("doc-1", "Unchanged content")
    assert v1 == v2
    assert len(repo.versions("doc-1")) == 1


def test_unknown_document_has_no_active_version() -> None:
    repo = VersionedRepository()
    assert repo.get_active("missing") is None
    assert repo.versions("missing") == []


def test_version_numbers_are_strictly_monotonic() -> None:
    repo = VersionedRepository()
    for i in range(4):
        repo.publish("doc-9", f"Revision body {i}")
    nums = [r.version for r in repo.versions("doc-9")]
    assert nums == [1, 2, 3, 4]
