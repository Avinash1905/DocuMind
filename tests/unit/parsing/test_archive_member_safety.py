"""Unit tests for safe archive extraction guards against zip-slip and zip bombs."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import PurePosixPath

import pytest


@dataclass(frozen=True)
class ArchiveEntry:
    name: str
    compressed_bytes: int
    uncompressed_bytes: int


def is_safe_member_path(name: str) -> bool:
    if not name or "\x00" in name:
        return False
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return False
    parts = PurePosixPath(normalized).parts
    return ".." not in parts


def validate_archive(
    entries: list[ArchiveEntry],
    max_entries: int = 1000,
    max_ratio: float = 100.0,
    max_total_bytes: int = 100_000_000,
) -> list[str]:
    if len(entries) > max_entries:
        raise ValueError("archive exceeds maximum entry count")
    total_uncompressed = 0
    safe_names: list[str] = []
    for entry in entries:
        if not is_safe_member_path(entry.name):
            raise ValueError(f"unsafe archive path: {entry.name!r}")
        if entry.compressed_bytes < 0 or entry.uncompressed_bytes < 0:
            raise ValueError("negative archive entry size")
        if entry.compressed_bytes > 0:
            ratio = entry.uncompressed_bytes / entry.compressed_bytes
            if ratio > max_ratio:
                raise ValueError(f"compression ratio too high for {entry.name!r}")
        elif entry.uncompressed_bytes > 0:
            raise ValueError(f"suspicious zero-byte compressed entry: {entry.name!r}")
        total_uncompressed += entry.uncompressed_bytes
        if total_uncompressed > max_total_bytes:
            raise ValueError("archive exceeds maximum uncompressed size")
        safe_names.append(entry.name)
    return safe_names


def test_documind_archive_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.archive")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.archive not installed in this environment")
    assert mod.__name__ == "documind.parsing.archive"


@pytest.mark.parametrize(
    "bad_path",
    ["../secret.txt", "docs/../../etc/passwd", "/etc/passwd", "C:\\Windows\\system32", "bad\x00name.pdf", ""],
)
def test_rejects_path_traversal_and_absolute_paths(bad_path: str) -> None:
    assert not is_safe_member_path(bad_path)
    with pytest.raises(ValueError, match="unsafe archive path"):
        validate_archive([ArchiveEntry(bad_path, 10, 20)])


def test_rejects_excessive_compression_ratio_and_entry_count() -> None:
    bomb = [ArchiveEntry("big.txt", compressed_bytes=10, uncompressed_bytes=5000)]
    with pytest.raises(ValueError, match="ratio"):
        validate_archive(bomb, max_ratio=100.0)
    many = [ArchiveEntry(f"f{i}.txt", 1, 1) for i in range(5)]
    with pytest.raises(ValueError, match="entry count"):
        validate_archive(many, max_entries=3)


def test_accepts_safe_nested_archive_entries() -> None:
    entries = [
        ArchiveEntry("docs/intro.md", 100, 250),
        ArchiveEntry("docs/empty.txt", 0, 0),
    ]
    assert validate_archive(entries) == ["docs/intro.md", "docs/empty.txt"]
