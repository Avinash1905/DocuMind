"""Document upload, retrieval, deletion, and ingestion job routes."""

from __future__ import annotations

import base64
import hashlib
import uuid
from typing import Any, Dict, List, Optional, Tuple

from documind.api.schemas import (
    DocumentRecord,
    DocumentStatus,
    DocumentUploadRequest,
    JobRecord,
    JobStatus,
    utc_now_iso,
)

try:
    from fastapi import APIRouter, HTTPException, Query, Request

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment,misc]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    Query = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False


def _decode_upload_bytes(payload: DocumentUploadRequest) -> bytes:
    if payload.content_base64:
        return base64.b64decode(payload.content_base64.encode("ascii"))
    if payload.text_content is not None:
        return payload.text_content.encode("utf-8")
    return b""


def _append_audit(state: Any, workspace_id: str, action: str, resource: str, details: Dict[str, Any]) -> None:
    events: List[Dict[str, Any]] = getattr(state, "audit_events", [])
    prev_hash = events[-1]["event_hash"] if events else "0" * 64
    ts = utc_now_iso()
    digest = hashlib.sha256(f"{prev_hash}|{workspace_id}|{action}|{resource}|{ts}".encode("utf-8")).hexdigest()
    events.append(
        {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "workspace_id": workspace_id,
            "actor": "api_user",
            "action": action,
            "resource": resource,
            "timestamp": ts,
            "prev_hash": prev_hash,
            "event_hash": digest,
            "details": details,
        }
    )


def ingest_document(state: Any, payload: DocumentUploadRequest) -> Tuple[DocumentRecord, JobRecord, bool]:
    """Store a document and enqueue an ingestion job, deduplicating by workspace SHA-256.

    Returns ``(document, job, is_duplicate)``.
    """
    raw = _decode_upload_bytes(payload)
    digest = hashlib.sha256(raw).hexdigest()

    for existing in state.documents.values():
        if (
            existing.get("workspace_id") == payload.workspace_id
            and existing.get("sha256") == digest
            and existing.get("status") != DocumentStatus.DELETED.value
        ):
            doc = DocumentRecord.model_validate({k: v for k, v in existing.items() if k != "_text"})
            job = JobRecord(
                job_id=existing.get("last_job_id", f"job_{uuid.uuid4().hex[:12]}"),
                document_id=doc.document_id,
                workspace_id=doc.workspace_id,
                status=JobStatus.SUCCEEDED,
                progress=1.0,
                stage="deduplicated",
            )
            return doc, job, True

    now = utc_now_iso()
    document_id = f"doc_{uuid.uuid4().hex[:12]}"
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    text_preview = raw.decode("utf-8", errors="replace")
    chunk_count = max(1, (len(text_preview) + 499) // 500) if text_preview else 0

    doc_dict = {
        "document_id": document_id,
        "workspace_id": payload.workspace_id,
        "filename": payload.filename,
        "content_type": payload.content_type,
        "size_bytes": len(raw),
        "sha256": digest,
        "status": DocumentStatus.INDEXED.value,
        "chunk_count": chunk_count,
        "tags": list(payload.tags),
        "metadata": dict(payload.metadata),
        "created_at": now,
        "updated_at": now,
        "_text": text_preview,
    }
    job_dict = {
        "job_id": job_id,
        "document_id": document_id,
        "workspace_id": payload.workspace_id,
        "status": JobStatus.SUCCEEDED.value,
        "progress": 1.0,
        "stage": "indexed",
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    state.documents[document_id] = doc_dict
    state.jobs[job_id] = job_dict
    _append_audit(
        state,
        payload.workspace_id,
        "document.uploaded",
        document_id,
        {"filename": payload.filename, "size_bytes": len(raw)},
    )

    doc = DocumentRecord.model_validate({k: v for k, v in doc_dict.items() if k != "_text"})
    job = JobRecord.model_validate(job_dict)
    return doc, job, False


def list_documents(state: Any, workspace_id: Optional[str] = None, include_deleted: bool = False) -> List[Dict[str, Any]]:
    """List documents filtered by workspace and deletion status."""
    items: List[Dict[str, Any]] = []
    for entry in state.documents.values():
        if workspace_id and entry.get("workspace_id") != workspace_id:
            continue
        if not include_deleted and entry.get("status") == DocumentStatus.DELETED.value:
            continue
        items.append({k: v for k, v in entry.items() if k != "_text"})
    return items


def delete_document(state: Any, document_id: str) -> bool:
    """Soft-delete a document by ID."""
    entry = state.documents.get(document_id)
    if entry is None or entry.get("status") == DocumentStatus.DELETED.value:
        return False
    entry["status"] = DocumentStatus.DELETED.value
    entry["updated_at"] = utc_now_iso()
    _append_audit(state, entry.get("workspace_id", "ws_default"), "document.deleted", document_id, {})
    return True


if _HAS_FASTAPI:
    router = APIRouter(tags=["documents"])

    @router.post("/documents", status_code=201)
    async def upload_document(payload: DocumentUploadRequest, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        doc, job, duplicate = ingest_document(state, payload)
        return {
            "document": doc.model_dump(),
            "job": job.model_dump(),
            "duplicate": duplicate,
        }

    @router.get("/documents")
    async def get_documents(
        request: Request,
        workspace_id: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        state = request.app.state.documind
        items = list_documents(state, workspace_id=workspace_id)
        return {"items": items, "total": len(items)}

    @router.get("/documents/{document_id}")
    async def get_document(document_id: str, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        entry = state.documents.get(document_id)
        if entry is None or entry.get("status") == DocumentStatus.DELETED.value:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
        return {k: v for k, v in entry.items() if k != "_text"}

    @router.get("/documents/{document_id}/content")
    async def get_document_content(document_id: str, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        entry = state.documents.get(document_id)
        if entry is None or entry.get("status") == DocumentStatus.DELETED.value:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
        return {
            "document_id": document_id,
            "filename": entry["filename"],
            "content": entry.get("_text", ""),
        }

    @router.delete("/documents/{document_id}")
    async def remove_document(document_id: str, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        if not delete_document(state, document_id):
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
        return {"document_id": document_id, "deleted": True}

    @router.get("/jobs/{job_id}")
    async def get_job_status(job_id: str, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job

else:
    router = None
