"""Tests for document ingestion, deduplication, and validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from documind.api.app import AppConfig, AppState
from documind.api.routes_documents import delete_document, ingest_document, list_documents
from documind.api.schemas import DocumentUploadRequest


def test_ingestion_deduplicates_identical_payloads() -> None:
    state = AppState(AppConfig())
    payload = DocumentUploadRequest(
        filename="policy.md",
        text_content="Encryption is required for all stored artifacts.",
        workspace_id="ws_default",
    )
    first_doc, first_job, first_dup = ingest_document(state, payload)
    second_doc, second_job, second_dup = ingest_document(state, payload)

    assert first_dup is False
    assert second_dup is True
    assert first_doc.document_id == second_doc.document_id
    assert first_job.progress == 1.0
    assert second_job.stage == "deduplicated"


def test_ingestion_computes_sha256_and_allows_soft_delete() -> None:
    state = AppState(AppConfig())
    content = "Retention policy is 365 days."
    payload = DocumentUploadRequest(filename="retention.txt", text_content=content)
    doc, _job, _dup = ingest_document(state, payload)

    assert doc.sha256 == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert len(list_documents(state)) == 1
    assert delete_document(state, doc.document_id) is True
    assert len(list_documents(state)) == 0
    assert delete_document(state, doc.document_id) is False


def test_temp_workspace_fixture_contains_expected_files(temp_workspace_dir: Path) -> None:
    names = sorted(p.name for p in temp_workspace_dir.iterdir())
    assert names == ["architecture.md", "q4_notes.txt", "security_policy.md"]


def test_ingestion_package_present_when_installed() -> None:
    ingestion = pytest.importorskip("documind.ingestion")
    assert ingestion is not None
