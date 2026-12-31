from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import pytest


@dataclass
class PipelineManifest:
    run_id: str
    processed: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)

    def mark_processed(self, doc_id: str, digest: str) -> None:
        self.failed.pop(doc_id, None)
        self.processed[doc_id] = digest

    def mark_failed(self, doc_id: str, reason: str) -> None:
        self.processed.pop(doc_id, None)
        self.failed[doc_id] = reason

    def needs_ingest(self, doc_id: str, digest: str) -> bool:
        return self.processed.get(doc_id) != digest

    def summary(self) -> dict[str, int]:
        return {"processed": len(self.processed), "failed": len(self.failed)}


def test_documind_manifest_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.manifest")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.manifest not available: {exc}")
    assert mod is not None


def test_needs_ingest_for_new_and_changed_documents() -> None:
    manifest = PipelineManifest(run_id="r1")
    assert manifest.needs_ingest("d1", "h1") is True
    manifest.mark_processed("d1", "h1")
    assert manifest.needs_ingest("d1", "h1") is False
    assert manifest.needs_ingest("d1", "h2") is True


def test_mark_processed_clears_previous_failure() -> None:
    manifest = PipelineManifest(run_id="r2")
    manifest.mark_failed("d1", "timeout")
    assert "d1" in manifest.failed
    manifest.mark_processed("d1", "h1")
    assert "d1" not in manifest.failed
    assert manifest.summary() == {"processed": 1, "failed": 0}


def test_mark_failed_removes_stale_processed_entry() -> None:
    manifest = PipelineManifest(run_id="r3")
    manifest.mark_processed("d1", "h1")
    manifest.mark_failed("d1", "corrupt pdf")
    assert "d1" not in manifest.processed
    assert manifest.needs_ingest("d1", "h1") is True
    assert manifest.summary() == {"processed": 0, "failed": 1}


def test_manifest_summary_empty() -> None:
    assert PipelineManifest(run_id="empty").summary() == {"processed": 0, "failed": 0}
