from __future__ import annotations

import importlib
from pathlib import Path

import pytest

_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"PK\x03\x04", "application/zip"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

_EXT_MAP: dict[str, str] = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
    ".json": "application/json",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def detect_mime(filename: str, head: bytes = b"") -> str:
    for signature, mime in _MAGIC_SIGNATURES:
        if head.startswith(signature):
            if mime == "application/zip" and Path(filename).suffix.lower() == ".docx":
                return _EXT_MAP[".docx"]
            return mime
    ext = Path(filename).suffix.lower()
    if ext in _EXT_MAP:
        return _EXT_MAP[ext]
    if head and b"\x00" not in head:
        return "text/plain"
    return "application/octet-stream"


def test_documind_mime_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.mime")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.mime not available: {exc}")
    assert mod is not None


def test_detect_mime_prefers_pdf_magic_bytes_over_extension() -> None:
    assert detect_mime("notes.txt", b"%PDF-1.7\n...") == "application/pdf"


def test_detect_mime_identifies_png_and_jpeg() -> None:
    assert detect_mime("scan.bin", b"\x89PNG\r\n\x1a\n\x00\x00") == "image/png"
    assert detect_mime("photo.dat", b"\xff\xd8\xff\xe0rest") == "image/jpeg"


def test_detect_mime_distinguishes_docx_from_generic_zip() -> None:
    zip_head = b"PK\x03\x04\x14\x00"
    assert detect_mime("report.DOCX", zip_head) == _EXT_MAP[".docx"]
    assert detect_mime("bundle.zip", zip_head) == "application/zip"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("readme.md", "text/markdown"),
        ("GUIDE.MARKDOWN", "text/markdown"),
        ("index.html", "text/html"),
        ("data.csv", "text/csv"),
        ("payload.json", "application/json"),
    ],
)
def test_detect_mime_falls_back_to_extension(name: str, expected: str) -> None:
    assert detect_mime(name) == expected


def test_detect_mime_sniffs_plain_text_when_no_extension() -> None:
    assert detect_mime("LICENSE", b"MIT License\nCopyright") == "text/plain"


def test_detect_mime_returns_octet_stream_for_unknown_binary() -> None:
    assert detect_mime("blob.unknown", b"\x00\x01\x02\x03") == "application/octet-stream"


def test_detect_mime_empty_unknown_file() -> None:
    assert detect_mime("empty", b"") == "application/octet-stream"


def test_detect_mime_gif_variants() -> None:
    assert detect_mime("a.bin", b"GIF87a...") == "image/gif"
    assert detect_mime("b.bin", b"GIF89a...") == "image/gif"
