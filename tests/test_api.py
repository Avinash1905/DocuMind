"""Tests for DocuMind API schemas, middleware, SDK client, and FastAPI factory."""

from __future__ import annotations

import pytest

from documind.api import (
    AppConfig,
    RateLimitRule,
    SlidingWindowRateLimiter,
    build_request_id,
    create_app,
    has_fastapi,
)
from documind.api.client import DocuMindClient
from documind.api.middleware import apply_cors_headers
from documind.api.schemas import DocumentUploadRequest, QaResponse, SearchRequest


def test_build_request_id_sanitizes_and_mints() -> None:
    assert build_request_id("trace-123") == "trace-123"
    assert build_request_id("bad\nheader").startswith("req_")
    assert build_request_id(None).startswith("req_")


def test_sliding_window_rate_limiter() -> None:
    limiter = SlidingWindowRateLimiter(RateLimitRule(max_requests=2, window_seconds=10.0))
    ok1, rem1, _ = limiter.allow("client-a", now=100.0)
    ok2, rem2, _ = limiter.allow("client-a", now=101.0)
    ok3, rem3, retry = limiter.allow("client-a", now=102.0)
    ok4, _, _ = limiter.allow("client-a", now=111.0)

    assert (ok1, rem1) == (True, 1)
    assert (ok2, rem2) == (True, 0)
    assert ok3 is False and rem3 == 0 and retry > 0
    assert ok4 is True


def test_apply_cors_headers_only_for_allowed_origin() -> None:
    allowed = ["https://app.documind.example"]
    granted = apply_cors_headers({}, "https://app.documind.example", allowed)
    denied = apply_cors_headers({}, "https://evil.example", allowed)

    assert granted["Access-Control-Allow-Origin"] == "https://app.documind.example"
    assert "Access-Control-Allow-Origin" not in denied


def test_schemas_support_model_dump() -> None:
    upload = DocumentUploadRequest(filename="notes.md", text_content="hello")
    search = SearchRequest(query="hello")
    qa = QaResponse(answer="hello", grounded=True, confidence=0.8)

    assert upload.model_dump()["filename"] == "notes.md"
    assert search.model_dump()["top_k"] == 10
    assert qa.model_dump()["grounded"] is True


def test_client_builds_headers_and_urls() -> None:
    client = DocuMindClient("https://api.documind.example/", api_key="secret", workspace_id="ws_1")
    assert client._url("/documents") == "https://api.documind.example/api/v1/documents"
    assert client._url("/health", prefixed=False) == "https://api.documind.example/health"
    headers = client._headers()
    assert headers["Authorization"] == "Bearer secret"
    assert headers["X-Workspace-ID"] == "ws_1"


def test_fastapi_health_and_document_lifecycle() -> None:
    if not has_fastapi():
        with pytest.raises(RuntimeError, match="FastAPI is not installed"):
            create_app()
        return

    testclient_mod = pytest.importorskip("fastapi.testclient")
    client = testclient_mod.TestClient(create_app(AppConfig()))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    created = client.post(
        "/api/v1/documents",
        json={"filename": "spec.md", "text_content": "Hybrid search uses BM25 and vectors."},
    )
    assert created.status_code == 201
    doc_id = created.json()["document"]["document_id"]

    search = client.post("/api/v1/search", json={"query": "BM25", "mode": "hybrid"})
    assert search.status_code == 200
    assert search.json()["total_hits"] == 1

    deleted = client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 200
