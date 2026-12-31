"""Tests for prompts, grounded citations, guardrails, and evaluation."""

from __future__ import annotations

from typing import Dict

import pytest

from documind.api.app import AppConfig, AppState
from documind.api.routes_documents import ingest_document
from documind.api.routes_qa import answer_with_citations, format_sse_events
from documind.api.schemas import DocumentUploadRequest, QaRequest


def test_qa_returns_grounded_citations(sample_documents: Dict[str, str]) -> None:
    state = AppState(AppConfig())
    for filename, text in sample_documents.items():
        ingest_document(state, DocumentUploadRequest(filename=filename, text_content=text))

    response = answer_with_citations(state, QaRequest(question="What encryption protects documents?"))
    assert response.grounded is True
    assert len(response.citations) >= 1
    assert "[cit_1]" in response.answer


def test_qa_abstains_when_no_evidence_found() -> None:
    state = AppState(AppConfig())
    response = answer_with_citations(state, QaRequest(question="What is the lunar colony budget?"))
    assert response.grounded is False
    assert response.citations == []
    assert len(response.warnings) == 1


def test_sse_stream_emits_tokens_citations_and_done(sample_documents: Dict[str, str]) -> None:
    state = AppState(AppConfig())
    ingest_document(state, DocumentUploadRequest(filename="q4.txt", text_content=sample_documents["q4_notes.txt"]))
    response = answer_with_citations(state, QaRequest(question="annual revenue"))
    frames = list(format_sse_events(response))

    assert any('"type": "token"' in frame for frame in frames)
    assert any('"type": "citations"' in frame for frame in frames)
    assert frames[-1].startswith("data: ") and '"type": "done"' in frames[-1]


def test_qa_package_present() -> None:
    qa = pytest.importorskip("documind.qa")
    assert qa is not None
