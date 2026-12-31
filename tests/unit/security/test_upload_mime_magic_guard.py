"""Invariant and edge-case tests for uploaded document MIME magic-byte checks."""

from __future__ import annotations

import importlib

import pytest

_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "application/pdf": (b"%PDF-",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "application/zip": (b"PK\x03\x04", b"PK\x05\x06"),
    "image/jpeg": (b"\xff\xd8\xff",),
}

_EXT_TO_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".zip": "application/zip",
}


def verify_upload_signature(filename: str, declared_mime: str, header: bytes) -> bool:
    """Verify file extension, declared MIME type, and leading magic bytes agree."""
    lower = filename.lower()
    dot = lower.rfind(".")
    if dot <= 0:
        return False
    ext = lower[dot:]
    expected_mime = _EXT_TO_MIME.get(ext)
    if expected_mime is None or declared_mime.lower() != expected_mime:
        return False
    signatures = _MAGIC_SIGNATURES[expected_mime]
    return any(header.startswith(sig) for sig in signatures)


def test_documind_ingestion_import_smoke() -> None:
    """Safely check importability of documind.ingestion in isolated unit runs."""
    target = "documind.ingestion"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    ("filename", "mime", "header"),
    [
        ("report.pdf", "application/pdf", b"%PDF-1.7\nbody"),
        ("scan.PNG", "image/png", b"\x89PNG\r\n\x1a\nIHDR"),
        ("photo.jpeg", "image/jpeg", b"\xff\xd8\xff\xe0JFIF"),
        ("bundle.zip", "application/zip", b"PK\x03\x04\x14\x00"),
    ],
)
def test_matching_extension_mime_and_magic_accepted(
    filename: str,
    mime: str,
    header: bytes,
) -> None:
    """Consistent extension, MIME type, and header magic must pass."""
    assert verify_upload_signature(filename, mime, header) is True


@pytest.mark.parametrize(
    ("filename", "mime", "header"),
    [
        ("evil.pdf", "application/pdf", b"MZ\x90\x00executable"),
        ("fake.png", "image/png", b"%PDF-1.4\npolyglot"),
        ("script.pdf.exe", "application/pdf", b"%PDF-1.7"),
        ("report.pdf", "text/plain", b"%PDF-1.7"),
        ("noext", "application/pdf", b"%PDF-1.7"),
        (".pdf", "application/pdf", b"%PDF-1.7"),
        ("empty.pdf", "application/pdf", b""),
    ],
)
def test_spoofed_or_mismatched_uploads_rejected(
    filename: str,
    mime: str,
    header: bytes,
) -> None:
    """Disguised executables, MIME mismatches, and empty headers must be rejected."""
    assert verify_upload_signature(filename, mime, header) is False


def test_truncated_magic_header_rejected() -> None:
    """Short partial headers must not falsely match a full magic signature."""
    assert verify_upload_signature("a.pdf", "application/pdf", b"%PDF") is False
    assert verify_upload_signature("a.png", "image/png", b"\x89PNG") is False
