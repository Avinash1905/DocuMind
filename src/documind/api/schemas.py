"""API request and response schemas with Pydantic/dataclass dual support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

try:
    from pydantic import BaseModel, Field

    _HAS_PYDANTIC = True
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]
    _HAS_PYDANTIC = False


def has_pydantic() -> bool:
    """Return True when Pydantic is available."""
    return _HAS_PYDANTIC


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SearchMode(str, Enum):
    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID = "hybrid"


class _FallbackModel:
    """Minimal serialization mixin matching Pydantic's ``model_dump`` API."""

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def model_validate(cls, data: Dict[str, Any]) -> Any:
        return cls(**data)


if _HAS_PYDANTIC:

    class DocumentUploadRequest(BaseModel):  # type: ignore[misc]
        filename: str = Field(..., min_length=1, max_length=255)
        content_type: str = Field(default="text/plain")
        content_base64: Optional[str] = None
        text_content: Optional[str] = None
        workspace_id: str = Field(default="ws_default")
        tags: List[str] = Field(default_factory=list)
        metadata: Dict[str, Any] = Field(default_factory=dict)

    class DocumentRecord(BaseModel):  # type: ignore[misc]
        document_id: str
        workspace_id: str = "ws_default"
        filename: str
        content_type: str = "text/plain"
        size_bytes: int = 0
        sha256: str = ""
        status: DocumentStatus = DocumentStatus.PENDING
        chunk_count: int = 0
        tags: List[str] = Field(default_factory=list)
        metadata: Dict[str, Any] = Field(default_factory=dict)
        created_at: str = Field(default_factory=utc_now_iso)
        updated_at: str = Field(default_factory=utc_now_iso)

    class JobRecord(BaseModel):  # type: ignore[misc]
        job_id: str
        document_id: str
        workspace_id: str = "ws_default"
        status: JobStatus = JobStatus.QUEUED
        progress: float = Field(default=0.0, ge=0.0, le=1.0)
        stage: str = "queued"
        error: Optional[str] = None
        created_at: str = Field(default_factory=utc_now_iso)
        updated_at: str = Field(default_factory=utc_now_iso)

    class SearchRequest(BaseModel):  # type: ignore[misc]
        query: str = Field(..., min_length=1, max_length=2000)
        workspace_id: str = "ws_default"
        mode: SearchMode = SearchMode.HYBRID
        top_k: int = Field(default=10, ge=1, le=100)
        alpha: float = Field(default=0.5, ge=0.0, le=1.0)
        filters: Dict[str, Any] = Field(default_factory=dict)

    class SearchHit(BaseModel):  # type: ignore[misc]
        document_id: str
        chunk_id: str
        score: float
        snippet: str
        page: Optional[int] = None
        metadata: Dict[str, Any] = Field(default_factory=dict)

    class SearchResponse(BaseModel):  # type: ignore[misc]
        query: str
        mode: SearchMode = SearchMode.HYBRID
        total_hits: int = 0
        latency_ms: float = 0.0
        hits: List[SearchHit] = Field(default_factory=list)

    class Citation(BaseModel):  # type: ignore[misc]
        citation_id: str
        document_id: str
        chunk_id: str
        quote: str
        page: Optional[int] = None
        confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    class QaRequest(BaseModel):  # type: ignore[misc]
        question: str = Field(..., min_length=1, max_length=4000)
        workspace_id: str = "ws_default"
        document_ids: List[str] = Field(default_factory=list)
        top_k: int = Field(default=6, ge=1, le=30)
        strict_citations: bool = True
        stream: bool = False

    class QaResponse(BaseModel):  # type: ignore[misc]
        answer: str
        citations: List[Citation] = Field(default_factory=list)
        grounded: bool = True
        confidence: float = Field(default=0.0, ge=0.0, le=1.0)
        latency_ms: float = 0.0
        warnings: List[str] = Field(default_factory=list)

    class WorkspaceRecord(BaseModel):  # type: ignore[misc]
        workspace_id: str
        name: str
        retention_days: int = Field(default=365, ge=1, le=3650)
        max_upload_mb: int = Field(default=50, ge=1, le=1024)
        members: List[Dict[str, str]] = Field(default_factory=list)
        created_at: str = Field(default_factory=utc_now_iso)

    class WorkspaceUpdateRequest(BaseModel):  # type: ignore[misc]
        name: Optional[str] = None
        retention_days: Optional[int] = Field(default=None, ge=1, le=3650)
        max_upload_mb: Optional[int] = Field(default=None, ge=1, le=1024)

    class MemberInviteRequest(BaseModel):  # type: ignore[misc]
        user_id: str
        email: str
        role: str = Field(default="viewer")

    class AuditEventRecord(BaseModel):  # type: ignore[misc]
        event_id: str
        workspace_id: str
        actor: str
        action: str
        resource: str
        timestamp: str = Field(default_factory=utc_now_iso)
        prev_hash: str = ""
        event_hash: str = ""
        details: Dict[str, Any] = Field(default_factory=dict)

else:

    @dataclass
    class DocumentUploadRequest(_FallbackModel):  # type: ignore[no-redef]
        filename: str
        content_type: str = "text/plain"
        content_base64: Optional[str] = None
        text_content: Optional[str] = None
        workspace_id: str = "ws_default"
        tags: List[str] = field(default_factory=list)
        metadata: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class DocumentRecord(_FallbackModel):  # type: ignore[no-redef]
        document_id: str
        filename: str
        workspace_id: str = "ws_default"
        content_type: str = "text/plain"
        size_bytes: int = 0
        sha256: str = ""
        status: DocumentStatus = DocumentStatus.PENDING
        chunk_count: int = 0
        tags: List[str] = field(default_factory=list)
        metadata: Dict[str, Any] = field(default_factory=dict)
        created_at: str = field(default_factory=utc_now_iso)
        updated_at: str = field(default_factory=utc_now_iso)

    @dataclass
    class JobRecord(_FallbackModel):  # type: ignore[no-redef]
        job_id: str
        document_id: str
        workspace_id: str = "ws_default"
        status: JobStatus = JobStatus.QUEUED
        progress: float = 0.0
        stage: str = "queued"
        error: Optional[str] = None
        created_at: str = field(default_factory=utc_now_iso)
        updated_at: str = field(default_factory=utc_now_iso)

    @dataclass
    class SearchRequest(_FallbackModel):  # type: ignore[no-redef]
        query: str
        workspace_id: str = "ws_default"
        mode: SearchMode = SearchMode.HYBRID
        top_k: int = 10
        alpha: float = 0.5
        filters: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class SearchHit(_FallbackModel):  # type: ignore[no-redef]
        document_id: str
        chunk_id: str
        score: float
        snippet: str
        page: Optional[int] = None
        metadata: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class SearchResponse(_FallbackModel):  # type: ignore[no-redef]
        query: str
        mode: SearchMode = SearchMode.HYBRID
        total_hits: int = 0
        latency_ms: float = 0.0
        hits: List[SearchHit] = field(default_factory=list)

    @dataclass
    class Citation(_FallbackModel):  # type: ignore[no-redef]
        citation_id: str
        document_id: str
        chunk_id: str
        quote: str
        page: Optional[int] = None
        confidence: float = 0.0

    @dataclass
    class QaRequest(_FallbackModel):  # type: ignore[no-redef]
        question: str
        workspace_id: str = "ws_default"
        document_ids: List[str] = field(default_factory=list)
        top_k: int = 6
        strict_citations: bool = True
        stream: bool = False

    @dataclass
    class QaResponse(_FallbackModel):  # type: ignore[no-redef]
        answer: str
        citations: List[Citation] = field(default_factory=list)
        grounded: bool = True
        confidence: float = 0.0
        latency_ms: float = 0.0
        warnings: List[str] = field(default_factory=list)

    @dataclass
    class WorkspaceRecord(_FallbackModel):  # type: ignore[no-redef]
        workspace_id: str
        name: str
        retention_days: int = 365
        max_upload_mb: int = 50
        members: List[Dict[str, str]] = field(default_factory=list)
        created_at: str = field(default_factory=utc_now_iso)

    @dataclass
    class WorkspaceUpdateRequest(_FallbackModel):  # type: ignore[no-redef]
        name: Optional[str] = None
        retention_days: Optional[int] = None
        max_upload_mb: Optional[int] = None

    @dataclass
    class MemberInviteRequest(_FallbackModel):  # type: ignore[no-redef]
        user_id: str
        email: str
        role: str = "viewer"

    @dataclass
    class AuditEventRecord(_FallbackModel):  # type: ignore[no-redef]
        event_id: str
        workspace_id: str
        actor: str
        action: str
        resource: str
        timestamp: str = field(default_factory=utc_now_iso)
        prev_hash: str = ""
        event_hash: str = ""
        details: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "AuditEventRecord",
    "Citation",
    "DocumentRecord",
    "DocumentStatus",
    "DocumentUploadRequest",
    "JobRecord",
    "JobStatus",
    "MemberInviteRequest",
    "QaRequest",
    "QaResponse",
    "SearchHit",
    "SearchMode",
    "SearchRequest",
    "SearchResponse",
    "WorkspaceRecord",
    "WorkspaceUpdateRequest",
    "has_pydantic",
    "utc_now_iso",
]
