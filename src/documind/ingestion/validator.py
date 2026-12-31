"""Magic-byte file validator and disk-backed quarantine store."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from documind.core.cache import sha256_bytes
from documind.core.exceptions import QuarantineError
from documind.core.utils import (
    atomic_write_bytes,
    detect_mime_from_bytes,
    detect_mime_from_extension,
    safe_filename,
)
from documind.ingestion.base import IngestionHook, RawArtifact

_EXECUTABLE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "Windows PE executable"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary / Java class"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit little-endian binary"),
    (b"#!", "Shell/script shebang executable"),
)

_OOXML_EXTENSIONS = {".docx", ".xlsx", ".pptx"}
_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".eml"}


@dataclass(frozen=True)
class ValidationPolicy:
    """Policy rules enforced by MagicByteValidator."""

    max_file_size_bytes: int = 50 * 1024 * 1024
    allow_empty: bool = False
    block_executables: bool = True
    require_mime_match: bool = True
    allowed_mime_types: frozenset[str] = field(default_factory=frozenset)
    blocked_extensions: frozenset[str] = field(
        default_factory=lambda: frozenset({".exe", ".dll", ".bat", ".cmd", ".sh", ".ps1", ".js"})
    )


@dataclass(frozen=True)
class ValidationReport:
    """Result produced when validating a file payload."""

    valid: bool
    detected_mime: str
    declared_mime: str
    reasons: tuple[str, ...] = ()
    content_hash: str = ""
    size_bytes: int = 0


@dataclass(frozen=True)
class QuarantineEntry:
    """Metadata describing a quarantined payload persisted on disk."""

    quarantine_id: str
    filename: str
    source_uri: str
    content_hash: str
    size_bytes: int
    detected_mime: str
    reasons: tuple[str, ...]
    quarantined_at: str
    payload_path: Path
    manifest_path: Path


class MagicByteValidator:
    """Validates artifacts against size, signature, spoofing, and executable policies."""

    def __init__(self, policy: ValidationPolicy | None = None) -> None:
        self.policy = policy or ValidationPolicy()

    def _detect_executable(self, payload: bytes) -> str | None:
        for sig, label in _EXECUTABLE_SIGNATURES:
            if payload.startswith(sig):
                return label
        return None

    def _mimes_compatible(self, ext: str, expected_mime: str, detected_mime: str) -> bool:
        if expected_mime == detected_mime:
            return True
        if expected_mime == "application/octet-stream":
            return True
        if ext in _OOXML_EXTENSIONS and detected_mime in {"application/zip", expected_mime}:
            return True
        if ext in _TEXT_EXTENSIONS and (
            detected_mime.startswith("text/") or detected_mime in {"application/xml", "application/json", expected_mime}
        ):
            return True
        return False

    def validate(self, payload: bytes, filename: str) -> ValidationReport:
        """Inspect raw payload bytes and return a structured ValidationReport."""
        reasons: list[str] = []
        ext = Path(filename).suffix.lower()
        size = len(payload)
        digest = sha256_bytes(payload)
        expected_mime = detect_mime_from_extension(filename)
        detected_mime = detect_mime_from_bytes(payload[:512], filename=filename)

        if not self.policy.allow_empty and size == 0:
            reasons.append("Empty file payload is not allowed")
        if size > self.policy.max_file_size_bytes:
            reasons.append(
                f"File size {size} exceeds max_file_size_bytes {self.policy.max_file_size_bytes}"
            )
        if ext in self.policy.blocked_extensions:
            reasons.append(f"Blocked file extension: {ext}")
        if self.policy.block_executables:
            exec_kind = self._detect_executable(payload)
            if exec_kind is not None:
                reasons.append(f"Executable signature detected: {exec_kind}")
        if self.policy.require_mime_match and size > 0:
            if not self._mimes_compatible(ext, expected_mime, detected_mime):
                reasons.append(
                    f"Extension/magic-byte mismatch: expected {expected_mime}, detected {detected_mime}"
                )
        if self.policy.allowed_mime_types and detected_mime not in self.policy.allowed_mime_types:
            reasons.append(f"MIME type '{detected_mime}' is not in allowed_mime_types")

        return ValidationReport(
            valid=len(reasons) == 0,
            detected_mime=detected_mime,
            declared_mime=expected_mime,
            reasons=tuple(reasons),
            content_hash=digest,
            size_bytes=size,
        )


class QuarantineStore:
    """Stores rejected artifacts alongside JSON manifests for security review."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def quarantine(
        self,
        artifact: RawArtifact,
        report: ValidationReport,
    ) -> QuarantineEntry:
        """Persist a rejected artifact and its diagnostic manifest."""
        qid = f"q_{uuid.uuid4().hex[:16]}"
        entry_dir = self.root_dir / qid
        entry_dir.mkdir(parents=True, exist_ok=True)
        clean_name = safe_filename(artifact.filename)
        payload_path = atomic_write_bytes(entry_dir / f"{clean_name}.quarantined", artifact.payload)
        timestamp = datetime.now(timezone.utc).isoformat()
        manifest = {
            "quarantine_id": qid,
            "filename": artifact.filename,
            "source_uri": artifact.source.uri,
            "content_hash": report.content_hash,
            "size_bytes": report.size_bytes,
            "detected_mime": report.detected_mime,
            "declared_mime": report.declared_mime,
            "reasons": list(report.reasons),
            "quarantined_at": timestamp,
        }
        manifest_path = atomic_write_bytes(
            entry_dir / "manifest.json",
            json.dumps(manifest, indent=2).encode("utf-8"),
        )
        return QuarantineEntry(
            quarantine_id=qid,
            filename=artifact.filename,
            source_uri=artifact.source.uri,
            content_hash=report.content_hash,
            size_bytes=report.size_bytes,
            detected_mime=report.detected_mime,
            reasons=report.reasons,
            quarantined_at=timestamp,
            payload_path=payload_path,
            manifest_path=manifest_path,
        )

    def list_entries(self) -> list[dict[str, object]]:
        """Read and return all quarantine manifests sorted by quarantine_id."""
        manifests: list[dict[str, object]] = []
        for path in sorted(self.root_dir.glob("q_*/manifest.json")):
            manifests.append(json.loads(path.read_text(encoding="utf-8")))
        return manifests

    def release(self, quarantine_id: str) -> bytes:
        """Return quarantined payload bytes for authorized inspection."""
        entry_dir = self.root_dir / quarantine_id
        files = list(entry_dir.glob("*.quarantined"))
        if not files:
            raise FileNotFoundError(f"Quarantine entry not found: {quarantine_id}")
        return files[0].read_bytes()

    def as_hook(self, validator: MagicByteValidator) -> IngestionHook:
        """Build an IngestionPipeline hook validating and quarantining bad artifacts."""

        def _hook(artifact: RawArtifact) -> RawArtifact:
            report = validator.validate(artifact.payload, artifact.filename)
            if not report.valid:
                entry = self.quarantine(artifact, report)
                raise QuarantineError(
                    f"Artifact quarantined ({entry.quarantine_id}): {'; '.join(report.reasons)}",
                    details={
                        "quarantine_id": entry.quarantine_id,
                        "reasons": list(report.reasons),
                    },
                )
            return artifact

        return _hook
