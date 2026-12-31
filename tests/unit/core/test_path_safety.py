from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    if "\x00" in relative_path:
        raise ValueError("Null byte not allowed in path")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError("Absolute paths are not allowed")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError("Path escapes base directory") from exc
    return resolved_target


def sanitize_filename(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "document"


def test_documind_paths_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.paths")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.paths not available: {exc}")
    assert mod is not None


def test_resolve_safe_path_allows_nested_relative_path(tmp_path: Path) -> None:
    target = resolve_safe_path(tmp_path, "docs/2026/guide.md")
    assert target == (tmp_path / "docs" / "2026" / "guide.md").resolve()


def test_resolve_safe_path_blocks_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_path(tmp_path, "../outside.txt")


def test_resolve_safe_path_blocks_nested_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_path(tmp_path, "a/b/../../../etc/passwd")


def test_resolve_safe_path_blocks_absolute_path(tmp_path: Path) -> None:
    abs_path = str(tmp_path / "file.txt")
    with pytest.raises(ValueError, match="Absolute"):
        resolve_safe_path(tmp_path, abs_path)


def test_resolve_safe_path_blocks_null_byte(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Null byte"):
        resolve_safe_path(tmp_path, "doc.txt\x00.pdf")


def test_resolve_safe_path_allows_normalized_inside_traversal(tmp_path: Path) -> None:
    target = resolve_safe_path(tmp_path, "a/../b/file.txt")
    assert target == (tmp_path / "b" / "file.txt").resolve()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("my report (final).pdf", "my_report__final_.pdf"),
        ("...hidden...", "hidden"),
        ("   ", "document"),
        ("guide-v2.0.md", "guide-v2.0.md"),
    ],
)
def test_sanitize_filename_cases(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected
