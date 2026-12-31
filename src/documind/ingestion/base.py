"""Connector protocol, raw artifact envelope, checkpoints, and pipeline base."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from documind.core.cache import sha256_bytes
from documind.core.exceptions import ConnectorError, DuplicateDocumentError, QuarantineError
from documind.core.logging import get_logger
from documind.core.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    SourceRef,
    utc_now,
)
from documind.core.utils import detect_mime_from_bytes

logger = get_logger("ingestion.base")


@dataclass(frozen=True)
class RawArtifact:
    """In-memory envelope holding raw bytes fetched from a connector."""

    source: SourceRef
    filename: str
    payload: bytes
    mime_type: str | None = None
    content_hash: str | None = None
    fetched_at: datetime = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_mime_type(self) -> str:
        """Return explicit MIME type or infer from payload magic bytes/filename."""
        if self.mime_type:
            return self.mime_type
        return detect_mime_from_bytes(self.payload[:512], filename=self.filename)

    def resolved_hash(self) -> str:
        """Return explicit SHA-256 digest or compute it from payload."""
        if self.content_hash:
            return self.content_hash
        return sha256_bytes(self.payload)

    @property
    def size_bytes(self) -> int:
        """Return raw payload size in bytes."""
        return len(self.payload)

    def to_document(self, workspace_id: str, *, title: str | None = None) -> Document:
        """Construct a pending Document domain model from this artifact."""
        return Document(
            workspace_id=workspace_id,
            title=title or self.filename,
            source=self.source,
            content_hash=self.resolved_hash(),
            size_bytes=self.size_bytes,
            mime_type=self.resolved_mime_type(),
            status=DocumentStatus.PENDING,
            metadata=dict(self.metadata),
        )


@dataclass
class ConnectorCheckpoint:
    """Opaque incremental cursor persisted across connector sync runs."""

    connector_name: str
    cursor: str | None = None
    last_synced_at: datetime | None = None
    state: dict[str, Any] = field(default_factory=dict)

    def advance(self, cursor: str | None, **extra_state: Any) -> None:
        """Move the checkpoint forward and update the sync timestamp."""
        self.cursor = cursor
        self.last_synced_at = utc_now()
        self.state.update(extra_state)


@dataclass(frozen=True)
class ConnectorConfig:
    """Common configuration shared by document connectors."""

    name: str
    workspace_id: str
    batch_size: int = 50
    max_file_size_bytes: int = 50 * 1024 * 1024
    include_extensions: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()


@runtime_checkable
class DocumentConnector(Protocol):
    """Structural protocol implemented by all ingestion source connectors."""

    @property
    def name(self) -> str:
        """Unique connector instance name."""
        ...

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries ready for ingestion since checkpoint."""
        ...

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Retrieve raw bytes for a discovered SourceRef."""
        ...

    def close(self) -> None:
        """Release underlying connections or file handles."""
        ...


class BaseConnector(ABC):
    """Abstract helper providing context-manager and health-check scaffolding."""

    def __init__(self, config: ConnectorConfig) -> None:
        self.config = config
        self._closed = False

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise ConnectorError(f"Connector '{self.name}' is closed", retryable=False)

    def _allowed_size(self, size_bytes: int) -> bool:
        return 0 <= size_bytes <= self.config.max_file_size_bytes

    def _allowed_extension(self, filename: str) -> bool:
        if not self.config.include_extensions:
            return True
        lower = filename.lower()
        return any(lower.endswith(ext.lower()) for ext in self.config.include_extensions)

    @abstractmethod
    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef items available from the source."""

    @abstractmethod
    def fetch(self, source: SourceRef) -> RawArtifact:
        """Download and wrap a single source item as a RawArtifact."""

    def health_check(self) -> bool:
        """Return True when the connector is open and ready."""
        return not self._closed

    def close(self) -> None:
        """Mark connector closed."""
        self._closed = True

    def __enter__(self) -> BaseConnector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


IngestionHook = Callable[[RawArtifact], RawArtifact]


@dataclass
class IngestionBatchResult:
    """Structured outcome returned by IngestionPipeline.run()."""

    job: IngestionJob
    documents: list[Document] = field(default_factory=list)
    duplicates: list[SourceRef] = field(default_factory=list)
    quarantined: list[tuple[SourceRef, str]] = field(default_factory=list)
    failures: list[tuple[SourceRef, str]] = field(default_factory=list)


class IngestionPipeline:
    """Coordinates discovery, fetching, pre-ingestion hooks, and document creation."""

    def __init__(
        self,
        workspace_id: str,
        *,
        hooks: Iterable[IngestionHook] = (),
        on_document: Callable[[Document, RawArtifact], None] | None = None,
    ) -> None:
        self.workspace_id = workspace_id
        self._hooks: list[IngestionHook] = list(hooks)
        self._on_document = on_document

    def add_hook(self, hook: IngestionHook) -> None:
        """Append a validation, enrichment, or deduplication hook."""
        self._hooks.append(hook)

    def process_artifact(self, artifact: RawArtifact) -> Document:
        """Run all hooks on a RawArtifact and produce a pending Document."""
        current = artifact
        for hook in self._hooks:
            current = hook(current)
        document = current.to_document(self.workspace_id)
        if self._on_document is not None:
            self._on_document(document, current)
        return document

    def run(
        self,
        connector: DocumentConnector,
        *,
        checkpoint: ConnectorCheckpoint | None = None,
        limit: int | None = None,
    ) -> IngestionBatchResult:
        """Execute a full discover -> fetch -> hook pass over a connector."""
        job = IngestionJob(workspace_id=self.workspace_id, connector=connector.name)
        job.start()
        result = IngestionBatchResult(job=job)

        for idx, source in enumerate(connector.discover(checkpoint)):
            if limit is not None and idx >= limit:
                break
            job.discovered_count += 1
            try:
                artifact = connector.fetch(source)
                document = self.process_artifact(artifact)
                result.documents.append(document)
                job.ingested_count += 1
            except DuplicateDocumentError:
                result.duplicates.append(source)
                job.duplicate_count += 1
            except QuarantineError as exc:
                result.quarantined.append((source, exc.message))
                job.quarantined_count += 1
            except Exception as exc:
                logger.warning("Ingestion failed for %s: %s", source.uri, exc)
                result.failures.append((source, str(exc)))
                job.failed_count += 1
                job.errors.append(f"{source.uri}: {exc}")

        job.finish()
        return result
