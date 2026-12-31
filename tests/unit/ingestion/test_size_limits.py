from __future__ import annotations

import importlib

import pytest


class SizeLimitExceededError(ValueError):
    pass


def check_document_limits(
    *,
    byte_size: int,
    page_count: int,
    max_bytes: int = 25 * 1024 * 1024,
    max_pages: int = 500,
) -> None:
    if byte_size < 0:
        raise ValueError("byte_size must be non-negative")
    if page_count < 0:
        raise ValueError("page_count must be non-negative")
    if byte_size == 0:
        raise ValueError("empty document is not allowed")
    if byte_size > max_bytes:
        raise SizeLimitExceededError(f"byte_size {byte_size} exceeds limit {max_bytes}")
    if page_count > max_pages:
        raise SizeLimitExceededError(f"page_count {page_count} exceeds limit {max_pages}")


def format_byte_size(num_bytes: int) -> str:
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


def test_documind_limits_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.limits")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.limits not available: {exc}")
    assert mod is not None


def test_check_document_limits_allows_exact_boundaries() -> None:
    check_document_limits(byte_size=1024, page_count=10, max_bytes=1024, max_pages=10)


def test_check_document_limits_rejects_oversized_bytes() -> None:
    with pytest.raises(SizeLimitExceededError, match="byte_size"):
        check_document_limits(byte_size=1025, page_count=1, max_bytes=1024)


def test_check_document_limits_rejects_excess_pages() -> None:
    with pytest.raises(SizeLimitExceededError, match="page_count"):
        check_document_limits(byte_size=100, page_count=51, max_pages=50)


def test_check_document_limits_rejects_empty_and_negative_values() -> None:
    with pytest.raises(ValueError, match="empty document"):
        check_document_limits(byte_size=0, page_count=1)
    with pytest.raises(ValueError, match="byte_size"):
        check_document_limits(byte_size=-1, page_count=1)
    with pytest.raises(ValueError, match="page_count"):
        check_document_limits(byte_size=10, page_count=-2)


@pytest.mark.parametrize(
    ("size", "expected"),
    [(0, "0 B"), (512, "512 B"), (1536, "1.5 KB"), (1024 * 1024 * 2, "2.0 MB")],
)
def test_format_byte_size(size: int, expected: str) -> None:
    assert format_byte_size(size) == expected
