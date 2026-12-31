"""Hybrid search and grounded Q&A citation routes."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from documind.api.schemas import (
    Citation,
    DocumentStatus,
    QaRequest,
    QaResponse,
    SearchHit,
    SearchMode,
    SearchRequest,
    SearchResponse,
)

try:
    from fastapi import APIRouter, Request
    from fastapi.responses import StreamingResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    StreamingResponse = Any  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _chunk_text(text: str, size: int = 500) -> List[str]:
    if not text:
        return []
    return [text[i : i + size] for i in range(0, len(text), size)]


def _score_chunk(query_tokens: List[str], chunk_text: str, mode: SearchMode, alpha: float) -> float:
    chunk_tokens = _tokenize(chunk_text)
    if not query_tokens or not chunk_tokens:
        return 0.0
    query_set = set(query_tokens)
    chunk_set = set(chunk_tokens)
    tf_overlap = sum(chunk_tokens.count(tok) for tok in query_set)
    bm25_like = tf_overlap / (len(chunk_tokens) + 12.0) * 12.0
    jaccard_like = len(query_set & chunk_set) / max(1, len(query_set | chunk_set))

    if mode == SearchMode.BM25:
        return round(bm25_like, 6)
    if mode == SearchMode.VECTOR:
        return round(jaccard_like, 6)
    return round(alpha * bm25_like + (1.0 - alpha) * jaccard_like, 6)


def run_hybrid_search(state: Any, request: SearchRequest) -> SearchResponse:
    """Execute lexical, semantic-proxy, or hybrid search across indexed documents."""
    started = time.monotonic()
    q_tokens = _tokenize(request.query)
    scored: List[Tuple[float, SearchHit]] = []

    for doc in state.documents.values():
        if doc.get("status") == DocumentStatus.DELETED.value:
            continue
        if doc.get("workspace_id") != request.workspace_id:
            continue
        if request.filters.get("document_ids") and doc["document_id"] not in request.filters["document_ids"]:
            continue
        chunks = _chunk_text(doc.get("_text", ""))
        for idx, chunk in enumerate(chunks):
            score = _score_chunk(q_tokens, chunk, request.mode, request.alpha)
            if score <= 0.0:
                continue
            hit = SearchHit(
                document_id=doc["document_id"],
                chunk_id=f"{doc['document_id']}_c{idx}",
                score=score,
                snippet=chunk[:240].strip(),
                page=idx + 1,
                metadata={"filename": doc.get("filename", "")},
            )
            scored.append((score, hit))

    scored.sort(key=lambda item: item[0], reverse=True)
    hits = [hit for _, hit in scored[: request.top_k]]
    elapsed_ms = (time.monotonic() - started) * 1000.0
    return SearchResponse(
        query=request.query,
        mode=request.mode,
        total_hits=len(scored),
        latency_ms=round(elapsed_ms, 2),
        hits=hits,
    )


def answer_with_citations(state: Any, request: QaRequest) -> QaResponse:
    """Produce a grounded answer with verifiable citations from matching chunks."""
    started = time.monotonic()
    search_req = SearchRequest(
        query=request.question,
        workspace_id=request.workspace_id,
        mode=SearchMode.HYBRID,
        top_k=request.top_k,
        filters={"document_ids": request.document_ids} if request.document_ids else {},
    )
    results = run_hybrid_search(state, search_req)
    warnings: List[str] = []

    if not results.hits:
        warnings.append("No supporting passages were found in the indexed workspace.")
        return QaResponse(
            answer="I could not find sufficient evidence in the workspace documents to answer that question.",
            citations=[],
            grounded=False,
            confidence=0.0,
            latency_ms=round((time.monotonic() - started) * 1000.0, 2),
            warnings=warnings,
        )

    citations: List[Citation] = []
    answer_parts: List[str] = []
    for idx, hit in enumerate(results.hits[:3], start=1):
        cit_id = f"cit_{idx}"
        confidence = min(1.0, round(hit.score * 1.5, 3))
        citations.append(
            Citation(
                citation_id=cit_id,
                document_id=hit.document_id,
                chunk_id=hit.chunk_id,
                quote=hit.snippet,
                page=hit.page,
                confidence=confidence,
            )
        )
        answer_parts.append(f"{hit.snippet} [{cit_id}]")

    avg_conf = round(sum(c.confidence for c in citations) / len(citations), 3)
    return QaResponse(
        answer="Based on the indexed documents: " + " ".join(answer_parts),
        citations=citations,
        grounded=True,
        confidence=avg_conf,
        latency_ms=round((time.monotonic() - started) * 1000.0, 2),
        warnings=warnings,
    )


def format_sse_events(response: QaResponse) -> Iterable[str]:
    """Yield Server-Sent Events frames for streaming Q&A clients."""
    for token in response.answer.split(" "):
        payload = json.dumps({"type": "token", "text": token + " "})
        yield f"data: {payload}\n\n"
    cit_payload = json.dumps({"type": "citations", "citations": [c.model_dump() for c in response.citations]})
    yield f"data: {cit_payload}\n\n"
    done_payload = json.dumps({"type": "done", "grounded": response.grounded, "confidence": response.confidence})
    yield f"data: {done_payload}\n\n"


if _HAS_FASTAPI:
    router = APIRouter(tags=["search", "qa"])

    @router.post("/search")
    async def search_documents(payload: SearchRequest, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        return run_hybrid_search(state, payload).model_dump()

    @router.post("/qa")
    async def ask_question(payload: QaRequest, request: Request) -> Any:
        state = request.app.state.documind
        response = answer_with_citations(state, payload)
        if payload.stream:
            return StreamingResponse(format_sse_events(response), media_type="text/event-stream")
        return response.model_dump()

else:
    router = None
