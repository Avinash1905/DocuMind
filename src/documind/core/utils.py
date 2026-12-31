"""MIME detection, safe path handling, URL validation, and text utilities."""

from __future__ import annotations

import ipaddress
import mimetypes
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

from documind.core.exceptions import ValidationError

EXTENSION_MIME_MAP: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
    ".xml": "application/xml",
    ".html": "text/html",
    ".htm": "text/html",
    ".eml": "message/rfc822",
    ".zip": "application/zip",
    ".tar": "application/x-tar",
    ".gz": "application/gzip",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_MAGIC_SIGNATURES: tuple[tuple[int, bytes, str], ...] = (
    (0, b"%PDF-", "application/pdf"),
    (0, b"\x89PNG\r\n\x1a\n", "image/png"),
    (0, b"\xff\xd8\xff", "image/jpeg"),
    (0, b"GIF87a", "image/gif"),
    (0, b"GIF89a", "image/gif"),
    (0, b"\x1f\x8b\x08", "application/gzip"),
    (0, b"PK\x03\x04", "application/zip"),
    (0, b"PK\x05\x06", "application/zip"),
    (0, b"PK\x07\x08", "application/zip"),
    (0, b"BZh", "application/x-bzip2"),
    (0, b"\xfd7zXZ\x00", "application/x-xz"),
    (257, b"ustar", "application/x-tar"),
    (0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "application/x-ole-storage"),
)

_FILENAME_BAD_CHARS = re.compile(r'[^A-Za-z0-9._-]+')
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_SLUG_BAD_CHARS = re.compile(r"[^a-z0-9]+")


def detect_mime_from_extension(filename: str | Path) -> str:
    """Infer MIME type from a filename extension, defaulting to octet-stream."""
    ext = Path(filename).suffix.lower()
    if ext in EXTENSION_MIME_MAP:
        return EXTENSION_MIME_MAP[ext]
    guessed, _ = mimetypes.guess_type(str(filename))
    return guessed or "application/octet-stream"


def detect_mime_from_bytes(header: bytes, *, filename: str | Path | None = None) -> str:
    """Detect MIME type from leading magic bytes with optional extension fallback."""
    for offset, signature, mime in _MAGIC_SIGNATURES:
        if len(header) >= offset + len(signature) and header[offset : offset + len(signature)] == signature:
            if mime == "application/zip" and filename is not None:
                ext_mime = detect_mime_from_extension(filename)
                if ext_mime.startswith("application/vnd.openxmlformats-officedocument"):
                    return ext_mime
            return mime

    stripped = header.lstrip()
    if stripped.startswith((b"<?xml", b"<rss", b"<urlset", b"<sitemapindex")):
        return "application/xml"
    if stripped.lower().startswith((b"<!doctype html", b"<html")):
        return "text/html"
    if filename is not None:
        return detect_mime_from_extension(filename)
    return "application/octet-stream"


def safe_filename(name: str, *, max_length: int = 128, fallback: str = "document") -> str:
    """Sanitize an untrusted filename to a portable, path-free basename."""
    base = Path(name.replace("\\", "/")).name
    normalized = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    cleaned = _FILENAME_BAD_CHARS.sub("_", normalized).strip("._-")
    if not cleaned:
        return fallback
    if len(cleaned) <= max_length:
        return cleaned
    stem, dot, ext = cleaned.rpartition(".")
    if dot and len(ext) < 12:
        allowed_stem = max(1, max_length - len(ext) - 1)
        return f"{stem[:allowed_stem]}.{ext}"
    return cleaned[:max_length]


def is_within_directory(base_dir: Path | str, target: Path | str) -> bool:
    """Return True if resolved target path resides inside resolved base_dir."""
    base_resolved = Path(base_dir).resolve()
    target_resolved = Path(target).resolve()
    try:
        target_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def safe_join(base_dir: Path | str, *parts: str) -> Path:
    """Join path components onto base_dir and reject traversal outside base_dir."""
    base_resolved = Path(base_dir).resolve()
    normalized_parts = [part.replace("\\", "/").lstrip("/") for part in parts]
    candidate = (base_resolved.joinpath(*normalized_parts)).resolve()
    if not is_within_directory(base_resolved, candidate):
        raise ValidationError(
            "Path escapes allowed base directory",
            details={"base_dir": str(base_resolved), "parts": list(parts)},
        )
    return candidate


def validate_url(
    url: str,
    *,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
    allow_private: bool = False,
) -> str:
    """Validate URL syntax, scheme, and optionally reject private/loopback IP literals."""
    if not url or not isinstance(url, str):
        raise ValidationError("URL must be a non-empty string")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValidationError(
            f"Unsupported URL scheme: {parsed.scheme!r}",
            details={"allowed_schemes": list(allowed_schemes)},
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValidationError(f"URL is missing a host: {url!r}")

    host = parsed.hostname.lower()
    if not allow_private:
        if host in {"localhost", "localhost.localdomain"}:
            raise ValidationError(f"Loopback host is not allowed: {host}")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
            raise ValidationError(f"Private or reserved IP address is not allowed: {ip}")
    return url.strip()


def normalize_whitespace(text: str, *, preserve_newlines: bool = True) -> str:
    """Collapse redundant whitespace while optionally retaining paragraph breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    if not preserve_newlines:
        return " ".join(cleaned.split())
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in cleaned.split("\n")]
    return _MULTI_NEWLINE.sub("\n\n", "\n".join(lines)).strip()


def slugify(text: str, *, max_length: int = 64) -> str:
    """Convert arbitrary text into a lowercase hyphenated slug."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_BAD_CHARS.sub("-", ascii_text.lower()).strip("-")
    return slug[:max_length].rstrip("-") or "item"


def human_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable IEC-style string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"


def ensure_directory(path: Path | str) -> Path:
    """Create a directory (including parents) if absent and return its Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Write bytes atomically using a sibling temporary file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".atomic_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target
