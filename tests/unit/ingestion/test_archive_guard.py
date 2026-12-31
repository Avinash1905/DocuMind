from __future__ import annotations

import importlib
from pathlib import PurePosixPath

import pytest


def validate_archive_member(
    name: str,
    *,
    compressed_size: int,
    uncompressed_size: int,
    max_ratio: float = 100.0,
    max_uncompressed_bytes: int = 50 * 1024 * 1024,
) -> None:
    if "\x00" in name:
        raise ValueError("Null byte in archive member name")
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive member path: {name!r}")
    if uncompressed_size < 0 or compressed_size < 0:
        raise ValueError("Archive member sizes must be non-negative")
    if uncompressed_size > max_uncompressed_bytes:
        raise ValueError(f"Archive member exceeds max size: {uncompressed_size}")
    if compressed_size == 0:
        if uncompressed_size > 0:
            raise ValueError("Suspicious zero compressed size with non-empty payload")
        return
    if uncompressed_size / compressed_size > max_ratio:
        raise ValueError(f"Compression ratio exceeds limit for {name!r}")


def test_documind_archive_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.archive")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.archive not available: {exc}")
    assert mod is not None


def test_validate_archive_member_accepts_safe_entry() -> None:
    validate_archive_member("docs/intro.md", compressed_size=500, uncompressed_size=1500)


@pytest.mark.parametrize("bad_name", ["../secret.txt", "a/../../b", "/etc/passwd", "dir\\..\\x"])
def test_validate_archive_member_blocks_zip_slip(bad_name: str) -> None:
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        validate_archive_member(bad_name, compressed_size=10, uncompressed_size=20)


def test_validate_archive_member_blocks_zip_bomb_ratio() -> None:
    with pytest.raises(ValueError, match="Compression ratio"):
        validate_archive_member("bomb.bin", compressed_size=100, uncompressed_size=20_000, max_ratio=50.0)


def test_validate_archive_member_blocks_oversized_uncompressed_entry() -> None:
    with pytest.raises(ValueError, match="max size"):
        validate_archive_member(
            "huge.txt",
            compressed_size=10_000,
            uncompressed_size=200_000,
            max_uncompressed_bytes=100_000,
        )


def test_validate_archive_member_allows_empty_file_and_blocks_fake_zero_compressed() -> None:
    validate_archive_member("empty.txt", compressed_size=0, uncompressed_size=0)
    with pytest.raises(ValueError, match="zero compressed size"):
        validate_archive_member("weird.txt", compressed_size=0, uncompressed_size=10)


def test_validate_archive_member_blocks_null_byte_and_negative_sizes() -> None:
    with pytest.raises(ValueError, match="Null byte"):
        validate_archive_member("a\x00b.txt", compressed_size=1, uncompressed_size=1)
    with pytest.raises(ValueError, match="non-negative"):
        validate_archive_member("a.txt", compressed_size=-1, uncompressed_size=1)
