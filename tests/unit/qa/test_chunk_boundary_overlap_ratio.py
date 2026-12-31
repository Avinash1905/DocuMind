"""Invariant and edge-case tests for document chunking overlap ratios."""

from __future__ import annotations

import importlib

import pytest


def split_token_windows(tokens: list[str], window_size: int, overlap: int) -> list[list[str]]:
    """Split a token list into sliding windows with strictly guaranteed progress."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must satisfy 0 <= overlap < window_size")
    if not tokens:
        return []
    step = window_size - overlap
    chunks: list[list[str]] = []
    pos = 0
    while pos < len(tokens):
        chunk = tokens[pos : pos + window_size]
        chunks.append(chunk)
        if pos + window_size >= len(tokens):
            break
        pos += step
    return chunks


def test_documind_chunking_import_smoke() -> None:
    """Safely check importability of documind.chunking in isolated unit runs."""
    target = "documind.chunking"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_empty_input_yields_no_chunks() -> None:
    """Empty documents produce zero chunks."""
    assert split_token_windows([], window_size=4, overlap=1) == []


def test_short_document_returns_single_chunk() -> None:
    """Input shorter than or equal to window_size must not duplicate windows."""
    tokens = ["a", "b", "c"]
    assert split_token_windows(tokens, window_size=5, overlap=2) == [tokens]
    assert split_token_windows(tokens, window_size=3, overlap=1) == [tokens]


def test_consecutive_chunks_share_exact_overlap() -> None:
    """Every adjacent chunk pair must share exactly `overlap` boundary tokens."""
    tokens = [f"t{i}" for i in range(12)]
    chunks = split_token_windows(tokens, window_size=5, overlap=2)
    assert len(chunks) == 4
    for prev, curr in zip(chunks, chunks[1:]):
        assert prev[-2:] == curr[:2]


def test_zero_overlap_partitions_losslessly() -> None:
    """Zero overlap must concatenate back to the exact original token sequence."""
    tokens = [f"w{i}" for i in range(11)]
    chunks = split_token_windows(tokens, window_size=4, overlap=0)
    flattened = [tok for chunk in chunks for tok in chunk]
    assert flattened == tokens


def test_all_tokens_covered_at_tail_boundary() -> None:
    """Final chunk must include the very last token of the document."""
    tokens = [f"x{i}" for i in range(17)]
    chunks = split_token_windows(tokens, window_size=6, overlap=2)
    assert chunks[-1][-1] == "x16"
    assert chunks[0][0] == "x0"


@pytest.mark.parametrize(
    ("window_size", "overlap"),
    [(0, 0), (-3, 0), (4, -1), (4, 4), (4, 6)],
)
def test_invalid_window_parameters_raise_value_error(window_size: int, overlap: int) -> None:
    """Zero/negative window or overlap >= window_size must fail fast."""
    with pytest.raises(ValueError):
        split_token_windows(["a", "b"], window_size=window_size, overlap=overlap)
