"""Core domain models for workspaces, documents, versions, chunks, and jobs."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a prefixed opaque identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class DocumentStatus(str, Enum):
    """Lifecycle states for an ingested document."""

    PENDING = "pending"
    VALIDATING = "validating"
    PARSING = "parsing"
    INDEXED = "indexed"
    DUPLICATE = "duplicate"
    QUARANTINED = "quarantined"
    FAILED = "failed"
    DELETED = "deleted"


class Modality(str, Enum):
    """Primary content modality of a document or chunk."""

    TEXT = "text"
    TABLE = "table"
    SLIDE = "slide"
    EMAIL = "email"
    IMAGE = "image"
    MIXED = "mixed"


class AccessLevel(str, Enum):
    """Visibility classification applied to workspaces and documents."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class JobStatus(str, Enum):
    """Execution states for an ingestion or parsing job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class ByteSpan:
    """Half-open byte offset range [start, end) within a document payload."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid ByteSpan({self.start}, {self.end})")

    @property
    def length(self) -> int:
        """Return the number of bytes covered by the span."""
        return self.end - self.start


@dataclass(frozen=True)
class SourceRef:
    """Origin descriptor pointing to where a document was ingested from."""

    connector: str
    uri: str
    external_id: str = ""
    etag: str | None = None
    last_modified: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the source reference to a JSON-compatible dictionary."""
        return {
            "connector": self.connector,
            "uri": self.uri,
            "external_id": self.external_id,
            "etag": self.etag,
            "last_modified": self.last_modified.isoformat() if self.last_modified else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class Workspace:
    """Logical tenant/project boundary owning documents and policies."""

    name: str
    workspace_id: str = field(default_factory=lambda: new_id("ws"))
    description: str = ""
    access_level: AccessLevel = AccessLevel.INTERNAL
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    tags: set[str] = field(default_factory=set)
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Workspace name must be non-empty")
        self.name = self.name.strip()

    def touch(self) -> None:
        """Update the modification timestamp."""
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        """Serialize workspace metadata."""
        return {
            "workspace_id": self.workspace_id,
            "name": self.name,
            "description": self.description,
            "access_level": self.access_level.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "tags": sorted(self.tags),
            "settings": dict(self.settings),
        }


@dataclass
class DocumentVersion:
    """Immutable snapshot metadata for a specific revision of a document."""

    document_id: str
    version_number: int
    content_hash: str
    size_bytes: int
    mime_type: str
    version_id: str = field(default_factory=lambda: new_id("ver"))
    created_at: datetime = field(default_factory=utc_now)
    created_by: str = "system"
    storage_uri: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.version_number < 1:
            raise ValueError("version_number must be >= 1")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be >= 0")


@dataclass
class Document:
    """Primary domain entity representing a tracked document inside a workspace."""

    workspace_id: str
    title: str
    source: SourceRef
    content_hash: str
    size_bytes: int
    mime_type: str
    document_id: str = field(default_factory=lambda: new_id("doc"))
    status: DocumentStatus = DocumentStatus.PENDING
    modality: Modality = Modality.TEXT
    access_level: AccessLevel = AccessLevel.INTERNAL
    language: str = "en"
    version: int = 1
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    labels: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

    def transition(self, new_status: DocumentStatus, *, error_message: str | None = None) -> None:
        """Move the document to a new lifecycle status and update timestamps."""
        self.status = new_status
        self.error_message = error_message
        self.updated_at = utc_now()

    def create_version(self, *, storage_uri: str = "", created_by: str = "system") -> DocumentVersion:
        """Create a DocumentVersion snapshot from the document's current state."""
        return DocumentVersion(
            document_id=self.document_id,
            version_number=self.version,
            content_hash=self.content_hash,
            size_bytes=self.size_bytes,
            mime_type=self.mime_type,
            created_by=created_by,
            storage_uri=storage_uri,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the document into a JSON-compatible dictionary."""
        return {
            "document_id": self.document_id,
            "workspace_id": self.workspace_id,
            "title": self.title,
            "source": self.source.to_dict(),
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
            "mime_type": self.mime_type,
            "status": self.status.value,
            "modality": self.modality.value,
            "access_level": self.access_level.value,
            "language": self.language,
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "labels": sorted(self.labels),
            "metadata": dict(self.metadata),
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class Chunk:
    """Indexable text or structured segment derived from a parsed document."""

    document_id: str
    workspace_id: str
    index: int
    text: str
    chunk_id: str = field(default_factory=lambda: new_id("chk"))
    modality: Modality = Modality.TEXT
    token_count: int = 0
    page_number: int | None = None
    section_path: tuple[str, ...] = ()
    byte_span: ByteSpan | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("Chunk index must be >= 0")

    @property
    def char_count(self) -> int:
        """Return the character length of the chunk content."""
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the chunk for indexing or transport."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "workspace_id": self.workspace_id,
            "index": self.index,
            "text": self.text,
            "modality": self.modality.value,
            "token_count": self.token_count,
            "page_number": self.page_number,
            "section_path": list(self.section_path),
            "byte_span": {"start": self.byte_span.start, "end": self.byte_span.end}
            if self.byte_span
            else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class IngestionJob:
    """Tracks execution metrics for a single connector ingestion run."""

    workspace_id: str
    connector: str
    job_id: str = field(default_factory=lambda: new_id("job"))
    status: JobStatus = JobStatus.QUEUED
    started_at: datetime | None = None
    finished_at: datetime | None = None
    discovered_count: int = 0
    ingested_count: int = 0
    duplicate_count: int = 0
    quarantined_count: int = 0
    failed_count: int = 0
    errors: list[str] = field(default_factory=list)

    def start(self) -> None:
        """Mark the job as running."""
        self.status = JobStatus.RUNNING
        self.started_at = utc_now()

    def finish(self) -> None:
        """Finalize the job status based on recorded counters."""
        self.finished_at = utc_now()
        if self.failed_count > 0 and self.ingested_count > 0:
            self.status = JobStatus.PARTIAL
        elif self.failed_count > 0:
            self.status = JobStatus.FAILED
        else:
            self.status = JobStatus.SUCCEEDED

    @property
    def duration_seconds(self) -> float | None:
        """Return elapsed wall-clock seconds when started."""
        if self.started_at is None:
            return None
        end = self.finished_at or utc_now()
        return max(0.0, (end - self.started_at).total_seconds())
