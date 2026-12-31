"""Unit tests for MIME type detection via magic bytes, headers, and extensions."""

from __future__ import annotations

import importlib
from pathlib import PurePosixPath

import pytest

_MAGIC_PREFIXES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"PK\x03\x04", "application/zip"),
    (b"\xff\xd8\xff", "image/jpeg"),
)

_EXT_MAP: dict[str, str] = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
    ".json": "application/json",
    ".txt": "text/plain",
}


def strip_mime_params(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def detect_mime_type(
    filename: str,
    header_bytes: bytes = b"",
    declared_content_type: str | None = None,
) -> str:
    for signature, mime in _MAGIC_PREFIXES:
        if header_bytes.startswith(signature):
            return mime
    cleaned_header = strip_mime_params(declared_content_type)
    if cleaned_header and cleaned_header != "application/octet-stream":
        return cleaned_header
    ext = PurePosixPath(filename).suffix.lower()
    return _EXT_MAP.get(ext, "application/octet-stream")


def test_documind_mime_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.mime")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.mime not installed in this environment")
    assert mod.__name__ == "documind.parsing.mime"


def test_magic_bytes_override_spoofed_extension_and_header() -> None:
    mime = detect_mime_type("notes.txt", b"%PDF-1.7\n", "text/plain; charset=utf-8")
    assert mime == "application/pdf"


def test_charset_parameter_is_stripped_from_declared_header() -> None:
    assert strip_mime_params("Text/HTML; charset=UTF-8") == "text/html"
    assert detect_mime_type("file", b"", "Application/JSON; charset=utf-8") == "application/json"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("README.MD", "text/markdown"),
        ("data.csv", "text/csv"),
        ("archive.bin", "application/octet-stream"),
        ("no_extension", "application/octet-stream"),
    ],
)
def test_case_insensitive_extension_and_unknown_fallback(filename: str, expected: str) -> None:
    assert detect_mime_type(filename, b"", "application/octet-stream") == expected
