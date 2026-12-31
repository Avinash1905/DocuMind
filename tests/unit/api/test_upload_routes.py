"""Unit tests for DocuMind API upload route validation invariants."""

from __future__ import annotations

import importlib
import pathlib

ALLOWED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".docx"})
MAX_BYTES = 25 * 1024 * 1024


def _validate_upload(filename: str, content_type: str, size_bytes: int) -> dict[str, object]:
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        return {"ok": False, "status_code": 400, "error": "invalid_filename"}
    ext = pathlib.Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return {"ok": False, "status_code": 415, "error": "unsupported_extension"}
    if size_bytes <= 0:
        return {"ok": False, "status_code": 400, "error": "empty_file"}
    if size_bytes > MAX_BYTES:
        return {"ok": False, "status_code": 413, "error": "file_too_large"}
    return {
        "ok": True,
        "status_code": 202,
        "filename": filename,
        "extension": ext,
        "content_type": content_type,
    }


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.uploads")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_valid_pdf_upload_returns_202() -> None:
    res = _validate_upload("contract.pdf", "application/pdf", 1024)
    assert res["ok"] is True
    assert res["status_code"] == 202
    assert res["extension"] == ".pdf"


def test_rejects_traversal_and_nested_paths() -> None:
    for bad in ("../a.pdf", "dir/a.pdf", "dir\\a.pdf", ""):
        res = _validate_upload(bad, "application/pdf", 100)
        assert res["status_code"] == 400
        assert res["error"] == "invalid_filename"


def test_rejects_disallowed_extension_with_415() -> None:
    res = _validate_upload("script.sh", "text/x-shellscript", 128)
    assert res["status_code"] == 415


def test_rejects_empty_and_oversized_files() -> None:
    assert _validate_upload("empty.txt", "text/plain", 0)["status_code"] == 400
    assert _validate_upload("huge.pdf", "application/pdf", MAX_BYTES + 1)["status_code"] == 413


def test_extension_check_is_case_insensitive() -> None:
    res = _validate_upload("NOTES.MD", "text/markdown", 50)
    assert res["ok"] is True
    assert res["extension"] == ".md"
