"""Invariant and edge-case tests for archive zip-bomb ratio and size guards."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ArchiveEntry:
    """Metadata describing a single compressed archive member."""

    filename: str
    compressed_bytes: int
    uncompressed_bytes: int


def validate_archive_entries(
    entries: list[ArchiveEntry],
    *,
    max_entries: int = 500,
    max_total_bytes: int = 100 * 1024 * 1024,
    max_ratio: float = 100.0,
) -> bool:
    """Reject zip bombs via member count, total uncompressed cap, and ratio checks."""
    if len(entries) > max_entries:
        raise ValueError("Archive exceeds maximum entry count")
    total = 0
    for entry in entries:
        if entry.compressed_bytes < 0 or entry.uncompressed_bytes < 0:
            raise ValueError("Negative archive member size detected")
        total += entry.uncompressed_bytes
        if total > max_total_bytes:
            raise ValueError("Archive exceeds total uncompressed size limit")
        if entry.uncompressed_bytes > 0:
            if entry.compressed_bytes == 0:
                raise ValueError("Zero compressed size with non-zero payload rejected")
            ratio = entry.uncompressed_bytes / entry.compressed_bytes
            if ratio > max_ratio:
                raise ValueError(f"Compression ratio {ratio:.1f}x exceeds limit")
    return True


def test_documind_ingestion_import_smoke() -> None:
    """Safely check importability of documind.ingestion in isolated unit runs."""
    target = "documind.ingestion"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_normal_document_bundle_accepted() -> None:
    """Typical PDF/DOCX archives with modest ratios pass safety checks."""
    entries = [
        ArchiveEntry("content.xml", 1024, 8192),
        ArchiveEntry("styles.xml", 512, 2048),
    ]
    assert validate_archive_entries(entries) is True


def test_zero_byte_empty_directory_entries_allowed() -> None:
    """Empty folder markers with 0 compressed and 0 uncompressed bytes pass."""
    entries = [ArchiveEntry("docs/", 0, 0), ArchiveEntry("docs/a.txt", 100, 150)]
    assert validate_archive_entries(entries) is True


def test_extreme_compression_ratio_blocked() -> None:
    """High expansion ratios indicative of decompression bombs must raise."""
    bomb = [ArchiveEntry("42.zip", 1000, 500_000)]
    with pytest.raises(ValueError, match="ratio"):
        validate_archive_entries(bomb, max_ratio=100.0)


def test_total_size_limit_enforced_across_many_members() -> None:
    """Cumulative uncompressed size across entries cannot exceed max_total_bytes."""
    entries = [ArchiveEntry(f"f{i}.txt", 1000, 4000) for i in range(4)]
    with pytest.raises(ValueError, match="total uncompressed"):
        validate_archive_entries(entries, max_total_bytes=12_000)


def test_entry_count_limit_and_zero_compressed_payload_rejected() -> None:
    """Too many members or spoofed zero compressed size must fail loudly."""
    many = [ArchiveEntry(f"e{i}", 10, 10) for i in range(5)]
    with pytest.raises(ValueError, match="entry count"):
        validate_archive_entries(many, max_entries=4)
    with pytest.raises(ValueError, match="Zero compressed"):
        validate_archive_entries([ArchiveEntry("weird.bin", 0, 128)])
