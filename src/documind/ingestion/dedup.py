"""SQLite-backed SHA-256 content deduplication ledger (pure stdlib)."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from documind.core.exceptions import DuplicateDocumentError
from documind.ingestion.base import IngestionHook, RawArtifact


@dataclass(frozen=True)
class DedupRecord:
    """Stored ledger entry identifying an already-ingested content digest."""

    workspace_id: str
    content_hash: str
    document_id: str
    source_uri: str
    size_bytes: int
    first_seen_at: datetime
    last_seen_at: datetime
    seen_count: int


@dataclass(frozen=True)
class DedupCheckResult:
    """Result returned by check_and_record()."""

    is_duplicate: bool
    record: DedupRecord


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


class DeduplicationLedger:
    """Thread-safe persistent ledger preventing duplicate document ingestion."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dedup_ledger (
                    workspace_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    document_id  TEXT NOT NULL,
                    source_uri   TEXT NOT NULL,
                    size_bytes   INTEGER NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at  TEXT NOT NULL,
                    seen_count    INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (workspace_id, content_hash)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_dedup_document_id
                ON dedup_ledger (document_id)
                """
            )
            self._conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DedupRecord:
        return DedupRecord(
            workspace_id=str(row["workspace_id"]),
            content_hash=str(row["content_hash"]),
            document_id=str(row["document_id"]),
            source_uri=str(row["source_uri"]),
            size_bytes=int(row["size_bytes"]),
            first_seen_at=_parse_iso(str(row["first_seen_at"])),
            last_seen_at=_parse_iso(str(row["last_seen_at"])),
            seen_count=int(row["seen_count"]),
        )

    def lookup(self, workspace_id: str, content_hash: str) -> DedupRecord | None:
        """Return an existing ledger record if the digest has been seen."""
        normalized = content_hash.lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dedup_ledger WHERE workspace_id = ? AND content_hash = ?",
                (workspace_id, normalized),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def exists(self, workspace_id: str, content_hash: str) -> bool:
        """Return True if the digest is already registered for workspace_id."""
        return self.lookup(workspace_id, content_hash) is not None

    def register(
        self,
        *,
        workspace_id: str,
        content_hash: str,
        document_id: str,
        source_uri: str,
        size_bytes: int,
    ) -> DedupCheckResult:
        """Atomically record a digest or increment seen_count if already present."""
        normalized = content_hash.lower()
        now = _utc_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM dedup_ledger WHERE workspace_id = ? AND content_hash = ?",
                (workspace_id, normalized),
            ).fetchone()
            if existing is not None:
                self._conn.execute(
                    """
                    UPDATE dedup_ledger
                    SET last_seen_at = ?, seen_count = seen_count + 1
                    WHERE workspace_id = ? AND content_hash = ?
                    """,
                    (now, workspace_id, normalized),
                )
                self._conn.commit()
                updated = self._conn.execute(
                    "SELECT * FROM dedup_ledger WHERE workspace_id = ? AND content_hash = ?",
                    (workspace_id, normalized),
                ).fetchone()
                return DedupCheckResult(is_duplicate=True, record=self._row_to_record(updated))

            self._conn.execute(
                """
                INSERT INTO dedup_ledger
                    (workspace_id, content_hash, document_id, source_uri, size_bytes,
                     first_seen_at, last_seen_at, seen_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (workspace_id, normalized, document_id, source_uri, size_bytes, now, now),
            )
            self._conn.commit()
            created = self._conn.execute(
                "SELECT * FROM dedup_ledger WHERE workspace_id = ? AND content_hash = ?",
                (workspace_id, normalized),
            ).fetchone()
            return DedupCheckResult(is_duplicate=False, record=self._row_to_record(created))

    def remove(self, workspace_id: str, content_hash: str) -> bool:
        """Delete a digest entry from the ledger."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM dedup_ledger WHERE workspace_id = ? AND content_hash = ?",
                (workspace_id, content_hash.lower()),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def remove_by_document(self, document_id: str) -> int:
        """Delete all ledger rows associated with document_id."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM dedup_ledger WHERE document_id = ?",
                (document_id,),
            )
            self._conn.commit()
            return cursor.rowcount

    def count(self, workspace_id: str | None = None) -> int:
        """Return total unique digests recorded globally or for one workspace."""
        with self._lock:
            if workspace_id is None:
                row = self._conn.execute("SELECT COUNT(*) FROM dedup_ledger").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM dedup_ledger WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()
            return int(row[0])

    def duplicate_hits(self, workspace_id: str | None = None) -> int:
        """Return cumulative number of duplicate encounters suppressed."""
        with self._lock:
            if workspace_id is None:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(seen_count - 1), 0) FROM dedup_ledger"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(seen_count - 1), 0) FROM dedup_ledger WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()
            return int(row[0])

    def as_hook(self, workspace_id: str) -> IngestionHook:
        """Build an IngestionPipeline hook rejecting duplicate artifacts."""

        def _hook(artifact: RawArtifact) -> RawArtifact:
            digest = artifact.resolved_hash()
            result = self.register(
                workspace_id=workspace_id,
                content_hash=digest,
                document_id=f"pending:{digest[:12]}",
                source_uri=artifact.source.uri,
                size_bytes=artifact.size_bytes,
            )
            if result.is_duplicate:
                raise DuplicateDocumentError(
                    f"Duplicate artifact skipped (sha256={digest[:12]})",
                    details={"content_hash": digest, "existing_document_id": result.record.document_id},
                )
            return artifact

        return _hook

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> DeduplicationLedger:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
