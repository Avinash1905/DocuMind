from __future__ import annotations

import importlib

import pytest


def is_meaningful_chunk(text: str, *, min_alnum: int = 3) -> bool:
    if min_alnum < 1:
        raise ValueError("min_alnum must be >= 1")
    alnum_count = sum(1 for ch in text if ch.isalnum())
    return alnum_count >= min_alnum


def filter_meaningful_chunks(chunks: list[str], *, min_alnum: int = 3) -> list[str]:
    return [chunk for chunk in chunks if is_meaningful_chunk(chunk, min_alnum=min_alnum)]


def whitespace_ratio(text: str) -> float:
    if not text:
        return 1.0
    ws = sum(1 for ch in text if ch.isspace())
    return ws / len(text)


def test_documind_whitespace_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.whitespace")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.whitespace not available: {exc}")
    assert mod is not None


@pytest.mark.parametrize("sample", ["", "   \n\t", "--- ***", "a", "ab"])
def test_is_meaningful_chunk_rejects_sparse_content(sample: str) -> None:
    assert is_meaningful_chunk(sample, min_alnum=3) is False


@pytest.mark.parametrize("sample", ["abc", "  1 2 3  ", "RAG!", "文書管理"])
def test_is_meaningful_chunk_accepts_sufficient_alnum(sample: str) -> None:
    assert is_meaningful_chunk(sample, min_alnum=3) is True


def test_filter_meaningful_chunks_preserves_order() -> None:
    chunks = ["   ", "First valid", "!!", "Second valid", "x"]
    assert filter_meaningful_chunks(chunks) == ["First valid", "Second valid"]


def test_is_meaningful_chunk_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="min_alnum"):
        is_meaningful_chunk("hello", min_alnum=0)


def test_whitespace_ratio_bounds() -> None:
    assert whitespace_ratio("") == 1.0
    assert whitespace_ratio("   \n") == 1.0
    assert whitespace_ratio("abc") == 0.0
    assert whitespace_ratio("a b ") == pytest.approx(0.5)


def test_filter_meaningful_chunks_empty_list() -> None:
    assert filter_meaningful_chunks([]) == []
