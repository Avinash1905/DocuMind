"""Deterministic workspace export bundle generator with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_FIXED_ZIP_TIME = (2025, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class ExportDocument:
    """Single document serialized inside a workspace export bundle."""

    doc_id: str
    title: str
    content: str
    content_type: str = "text/plain"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ManifestEntry:
    """Integrity entry recorded for each file inside the archive."""

    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ExportManifest:
    """Top-level manifest bundled at ``manifest.json``."""

    bundle_version: str
    workspace_id: str
    exported_at: float
    document_count: int
    audit_event_count: int
    entries: tuple[ManifestEntry, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize the manifest as deterministic formatted JSON."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)


@dataclass(frozen=True)
class ExportBundle:
    """Generated ZIP archive bytes paired with its structured manifest."""

    archive_bytes: bytes
    manifest: ExportManifest

    @property
    def archive_sha256(self) -> str:
        """SHA-256 digest of the complete ZIP archive."""
        return hashlib.sha256(self.archive_bytes).hexdigest()


def _sanitize_filename(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw.strip()).strip("._")
    return cleaned or "item"


def _extension_for(content_type: str) -> str:
    mapping = {
        "text/plain": ".txt",
        "text/markdown": ".md",
        "application/json": ".json",
        "text/csv": ".csv",
    }
    return mapping.get(content_type.lower(), ".bin")


def _write_deterministic(zf: zipfile.ZipFile, path: str, payload: bytes) -> ManifestEntry:
    info = zipfile.ZipInfo(filename=path, date_time=_FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, payload)
    digest = hashlib.sha256(payload).hexdigest()
    return ManifestEntry(path=path, size_bytes=len(payload), sha256=digest)


class WorkspaceExporter:
    """Package a workspace's documents, metadata, and audit trail into a ZIP bundle."""

    def __init__(self, *, bundle_version: str = "1.0") -> None:
        self.bundle_version = bundle_version

    def build(
        self,
        *,
        workspace_id: str,
        documents: Sequence[ExportDocument],
        audit_events: Sequence[Mapping[str, Any]] = (),
        workspace_metadata: Mapping[str, Any] | None = None,
        exported_at: float | None = None,
    ) -> ExportBundle:
        """Create a deterministic ZIP bundle containing content, audit logs, and manifest."""
        if not workspace_id.strip():
            raise ValueError("workspace_id must be non-empty")

        timestamp = round(exported_at if exported_at is not None else time.time(), 3)
        buffer = io.BytesIO()
        entries: list[ManifestEntry] = []

        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            sorted_docs = sorted(documents, key=lambda d: d.doc_id)
            doc_index: list[dict[str, Any]] = []

            for doc in sorted_docs:
                safe_id = _sanitize_filename(doc.doc_id)
                ext = _extension_for(doc.content_type)
                rel_path = f"documents/{safe_id}{ext}"
                raw_bytes = doc.content.encode("utf-8")
                entries.append(_write_deterministic(zf, rel_path, raw_bytes))
                doc_index.append(
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "content_type": doc.content_type,
                        "path": rel_path,
                        "metadata": dict(doc.metadata),
                    }
                )

            index_bytes = json.dumps(doc_index, indent=2, sort_keys=True).encode("utf-8")
            entries.append(_write_deterministic(zf, "metadata/documents.json", index_bytes))

            ws_meta_bytes = json.dumps(
                dict(workspace_metadata or {}), indent=2, sort_keys=True
            ).encode("utf-8")
            entries.append(_write_deterministic(zf, "metadata/workspace.json", ws_meta_bytes))

            if audit_events:
                jsonl = "\n".join(json.dumps(dict(ev), sort_keys=True) for ev in audit_events)
                entries.append(_write_deterministic(zf, "audit/events.jsonl", jsonl.encode("utf-8")))

            manifest = ExportManifest(
                bundle_version=self.bundle_version,
                workspace_id=workspace_id,
                exported_at=timestamp,
                document_count=len(sorted_docs),
                audit_event_count=len(audit_events),
                entries=tuple(sorted(entries, key=lambda e: e.path)),
                metadata=dict(workspace_metadata or {}),
            )
            _write_deterministic(zf, "manifest.json", manifest.to_json().encode("utf-8"))

        return ExportBundle(archive_bytes=buffer.getvalue(), manifest=manifest)


def verify_export_bundle(archive_bytes: bytes) -> tuple[bool, list[str]]:
    """Verify every file listed in ``manifest.json`` matches its SHA-256 checksum."""
    errors: list[str] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        return False, [f"Invalid ZIP archive: {exc}"]

    with zf:
        if "manifest.json" not in zf.namelist():
            return False, ["Missing manifest.json"]
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        for entry in manifest.get("entries", ()):
            path = str(entry["path"])
            expected_hash = str(entry["sha256"])
            expected_size = int(entry["size_bytes"])
            if path not in zf.namelist():
                errors.append(f"Missing archived file: {path}")
                continue
            payload = zf.read(path)
            if len(payload) != expected_size:
                errors.append(f"Size mismatch for {path}: {len(payload)} != {expected_size}")
            actual_hash = hashlib.sha256(payload).hexdigest()
            if actual_hash != expected_hash:
                errors.append(f"Checksum mismatch for {path}")
    return len(errors) == 0, errors
