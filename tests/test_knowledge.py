"""Tests for chunking, BM25, vector, and hybrid retrieval."""

from __future__ import annotations

from typing import Dict

import pytest

from documind.api.app import AppConfig, AppState
from documind.api.routes_documents import ingest_document
from documind.api.routes_qa import run_hybrid_search
from documind.api.schemas import DocumentUploadRequest, SearchMode, SearchRequest


@pytest.mark.parametrize("mode", [SearchMode.BM25, SearchMode.VECTOR, SearchMode.HYBRID])
def test_search_modes_rank_relevant_document_first(sample_documents: Dict[str, str], mode: SearchMode) -> None:
    state = AppState(AppConfig())
    for filename, text in sample_documents.items():
        ingest_document(state, DocumentUploadRequest(filename=filename, text_content=text))

    response = run_hybrid_search(
        state,
        SearchRequest(query="BM25 reciprocal rank fusion", mode=mode, top_k=3),
    )
    assert response.total_hits >= 1
    assert response.hits[0].metadata["filename"] == "architecture.md"
    assert response.hits[0].score > 0


def test_knowledge_package_present() -> None:
    knowledge = pytest.importorskip("documind.knowledge")
    assert knowledge is not None
