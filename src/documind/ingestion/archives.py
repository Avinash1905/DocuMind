"""Safe ZIP and TAR archive unpacker with zip-slip and zip-bomb protections."""

from __future__ import annotations

import io
import posixpath
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from documind.core.cache import sha256_bytes
from documind.core.exceptions import ArchiveSecurityError
from documind.core.models import SourceRef
from documind.core.utils import detect_mime_from_bytes, is_within_directory
from documind.ingestion.base import RawArtifact


@dataclass(frozen=True)
class ArchiveLimits:
    """Resource and security limits enforced during archive extraction."""

    max_entries: int = 1000
    max_single_file_bytes: int = 25 * 1024 * 1024
    max_total_bytes: int = 100 * 1024 * 1024
    max_compression_ratio: float = 100.0
    max_depth: int = 3
    allow_symlinks: bool = False


@dataclass(frozen=True)
class ExtractedEntry:
    """Metadata and payload for a single extracted archive member."""

    member_path: str
    filename: str
    payload: bytes
    mime_type: str
    content_hash: str
    depth: int = 1


@dataclass
class ArchiveInspection:
    """Summary of an archive inspection before or after unpacking."""

    archive_format: str
    entry_count: int
    total_uncompressed_bytes: int
    entries: list[str] = field(default_factory=list)


def validate_member_path(member_name: str) -> str:
    """Validate and normalize an archive member path against zip-slip traversal."""
    if "\x00" in member_name:
        raise ArchiveSecurityError(f"Archive member contains NUL byte: {member_name!r}")
    replaced = member_name.replace("\\", "/")
    if replaced.startswith("/") or (len(replaced) >= 2 and replaced[1] == ":"):
        raise ArchiveSecurityError(f"Absolute archive member path rejected: {member_name!r}")
    normalized = posixpath.normpath(replaced)
    parts = PurePosixPath(normalized).parts
    if normalized in {".", ""} or ".." in parts:
        raise ArchiveSecurityError(f"Path traversal detected in archive member: {member_name!r}")
    return normalized


def zip_slip_safe_path(dest_dir: Path | str, member_name: str) -> Path:
    """Resolve member_name under dest_dir and guarantee containment."""
    safe_rel = validate_member_path(member_name)
    base = Path(dest_dir).resolve()
    target = (base / safe_rel).resolve()
    if not is_within_directory(base, target):
        raise ArchiveSecurityError(
            f"Archive member escapes destination directory: {member_name!r}",
            details={"dest_dir": str(base), "member": member_name},
        )
    return target


def detect_archive_format(filename: str, payload: bytes) -> str | None:
    """Detect whether payload represents a supported ZIP or TAR archive."""
    lower = filename.lower()
    if payload[:4] in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}:
        if lower.endswith((".docx", ".xlsx", ".pptx")):
            return None
        return "zip"
    if len(payload) >= 262 and payload[257:262] == b"ustar":
        return "tar"
    if payload[:2] == b"\x1f\x8b" and lower.endswith((".tar.gz", ".tgz")):
        return "tar"
    if payload[:3] == b"BZh" and lower.endswith((".tar.bz2", ".tbz2")):
        return "tar"
    if payload[:6] == b"\xfd7zXZ\x00" and lower.endswith((".tar.xz", ".txz")):
        return "tar"
    return None


class ArchiveUnpacker:
    """Extracts ZIP/TAR archives in-memory or to disk with strict security guards."""

    def __init__(self, limits: ArchiveLimits | None = None) -> None:
        self.limits = limits or ArchiveLimits()

    def _check_ratio(self, member_name: str, compressed: int, uncompressed: int) -> None:
        if uncompressed <= 0:
            return
        if compressed <= 0:
            if uncompressed > self.limits.max_single_file_bytes:
                raise ArchiveSecurityError(f"Suspicious zero-size compressed member: {member_name}")
            return
        ratio = uncompressed / compressed
        if ratio > self.limits.max_compression_ratio:
            raise ArchiveSecurityError(
                f"Compression ratio {ratio:.1f}x exceeds limit {self.limits.max_compression_ratio:.1f}x",
                details={"member": member_name, "ratio": round(ratio, 2)},
            )

    def _read_stream_bounded(self, stream: io.BufferedIOBase | object, member_name: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        read = stream.read  # type: ignore[attr-defined]
        while True:
            chunk = read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > self.limits.max_single_file_bytes:
                raise ArchiveSecurityError(
                    f"Archive member '{member_name}' exceeds max_single_file_bytes",
                    details={"member": member_name, "limit": self.limits.max_single_file_bytes},
                )
            chunks.append(chunk)
        return b"".join(chunks)

    def unpack_zip(self, data: bytes, *, depth: int = 1) -> list[ExtractedEntry]:
        """Safely unpack a ZIP byte payload."""
        results: list[ExtractedEntry] = []
        total_bytes = 0
        try:
            with zipfile.ZipFile(io.BytesIO(data), mode="r") as zf:
                infos = zf.infolist()
                if len(infos) > self.limits.max_entries:
                    raise ArchiveSecurityError(
                        f"ZIP entry count {len(infos)} exceeds limit {self.limits.max_entries}"
                    )
                for info in infos:
                    if info.is_dir():
                        continue
                    safe_path = validate_member_path(info.filename)
                    unix_mode = info.external_attr >> 16
                    if (unix_mode & 0o170000) == 0o120000 and not self.limits.allow_symlinks:
                        raise ArchiveSecurityError(f"Symlink entry rejected in ZIP: {info.filename}")
                    if info.file_size > self.limits.max_single_file_bytes:
                        raise ArchiveSecurityError(
                            f"ZIP member '{safe_path}' exceeds single-file limit ({info.file_size} bytes)"
                        )
                    self._check_ratio(safe_path, info.compress_size, info.file_size)
                    with zf.open(info, mode="r") as handle:
                        payload = self._read_stream_bounded(handle, safe_path)
                    total_bytes += len(payload)
                    if total_bytes > self.limits.max_total_bytes:
                        raise ArchiveSecurityError("Archive exceeds max_total_bytes limit")
                    nested_fmt = detect_archive_format(safe_path, payload)
                    if nested_fmt and depth < self.limits.max_depth:
                        results.extend(self.unpack_bytes(payload, safe_path, depth=depth + 1))
                    else:
                        filename = PurePosixPath(safe_path).name
                        results.append(
                            ExtractedEntry(
                                member_path=safe_path,
                                filename=filename,
                                payload=payload,
                                mime_type=detect_mime_from_bytes(payload[:512], filename=filename),
                                content_hash=sha256_bytes(payload),
                                depth=depth,
                            )
                        )
        except zipfile.BadZipFile as exc:
            raise ArchiveSecurityError(f"Invalid ZIP archive: {exc}", cause=exc) from exc
        return results

    def unpack_tar(self, data: bytes, *, depth: int = 1) -> list[ExtractedEntry]:
        """Safely unpack a TAR (optionally compressed) byte payload."""
        results: list[ExtractedEntry] = []
        total_bytes = 0
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                members = tf.getmembers()
                if len(members) > self.limits.max_entries:
                    raise ArchiveSecurityError(
                        f"TAR entry count {len(members)} exceeds limit {self.limits.max_entries}"
                    )
                for member in members:
                    if member.isdir():
                        continue
                    if (member.issym() or member.islnk()) and not self.limits.allow_symlinks:
                        raise ArchiveSecurityError(f"Link entry rejected in TAR: {member.name}")
                    if not member.isfile():
                        continue
                    safe_path = validate_member_path(member.name)
                    if member.size > self.limits.max_single_file_bytes:
                        raise ArchiveSecurityError(
                            f"TAR member '{safe_path}' exceeds single-file limit ({member.size} bytes)"
                        )
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    payload = self._read_stream_bounded(extracted, safe_path)
                    total_bytes += len(payload)
                    if total_bytes > self.limits.max_total_bytes:
                        raise ArchiveSecurityError("Archive exceeds max_total_bytes limit")
                    nested_fmt = detect_archive_format(safe_path, payload)
                    if nested_fmt and depth < self.limits.max_depth:
                        results.extend(self.unpack_bytes(payload, safe_path, depth=depth + 1))
                    else:
                        filename = PurePosixPath(safe_path).name
                        results.append(
                            ExtractedEntry(
                                member_path=safe_path,
                                filename=filename,
                                payload=payload,
                                mime_type=detect_mime_from_bytes(payload[:512], filename=filename),
                                content_hash=sha256_bytes(payload),
                                depth=depth,
                            )
                        )
        except tarfile.TarError as exc:
            raise ArchiveSecurityError(f"Invalid TAR archive: {exc}", cause=exc) from exc
        return results

    def unpack_bytes(self, data: bytes, filename: str, *, depth: int = 1) -> list[ExtractedEntry]:
        """Dispatch unpacking based on detected archive format."""
        fmt = detect_archive_format(filename, data)
        if fmt == "zip":
            return self.unpack_zip(data, depth=depth)
        if fmt == "tar":
            return self.unpack_tar(data, depth=depth)
        raise ArchiveSecurityError(f"Unsupported or unrecognized archive format: {filename}")

    def unpack_to_artifacts(self, artifact: RawArtifact) -> list[RawArtifact]:
        """Unpack an archive RawArtifact into child RawArtifact instances."""
        entries = self.unpack_bytes(artifact.payload, artifact.filename)
        return [
            RawArtifact(
                source=SourceRef(
                    connector=artifact.source.connector,
                    uri=f"{artifact.source.uri}!/{entry.member_path}",
                    external_id=f"{artifact.source.external_id}:{entry.member_path}",
                    metadata={"parent_uri": artifact.source.uri, "archive_depth": entry.depth},
                ),
                filename=entry.filename,
                payload=entry.payload,
                mime_type=entry.mime_type,
                content_hash=entry.content_hash,
            )
            for entry in entries
        ]

    def extract_to_directory(self, data: bytes, filename: str, dest_dir: Path | str) -> list[Path]:
        """Safely write extracted archive members to dest_dir."""
        written: list[Path] = []
        base = Path(dest_dir).resolve()
        base.mkdir(parents=True, exist_ok=True)
        for entry in self.unpack_bytes(data, filename):
            target = zip_slip_safe_path(base, entry.member_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry.payload)
            written.append(target)
        return written
