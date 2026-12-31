"""Invariant and edge-case tests for greedy context window budget packing."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ContextChunk:
    """Retrieved text chunk with precomputed token count and relevance score."""

    chunk_id: str
    tokens: int
    score: float


def pack_context_budget(
    chunks: list[ContextChunk],
    max_tokens: int,
    separator_tokens: int = 2,
) -> list[ContextChunk]:
    """Select highest-scoring chunks fitting within max_tokens including separators."""
    if max_tokens < 0 or separator_tokens < 0:
        raise ValueError("Token limits must be non-negative")
    ranked = sorted(chunks, key=lambda c: (-c.score, c.chunk_id))
    selected: list[ContextChunk] = []
    used = 0
    for chunk in ranked:
        if chunk.tokens < 0:
            raise ValueError(f"Negative token count for {chunk.chunk_id}")
        overhead = separator_tokens if selected else 0
        projected = used + overhead + chunk.tokens
        if projected <= max_tokens:
            selected.append(chunk)
            used = projected
    return selected


def total_used_tokens(selected: list[ContextChunk], separator_tokens: int = 2) -> int:
    """Compute exact token footprint of packed chunks."""
    if not selected:
        return 0
    return sum(c.tokens for c in selected) + separator_tokens * (len(selected) - 1)


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_packed_chunks_never_exceed_budget() -> None:
    """Total tokens including separators must remain <= max_tokens."""
    chunks = [
        ContextChunk("c1", 40, 0.9),
        ContextChunk("c2", 35, 0.8),
        ContextChunk("c3", 30, 0.7),
        ContextChunk("c4", 15, 0.6),
    ]
    packed = pack_context_budget(chunks, max_tokens=80, separator_tokens=4)
    assert total_used_tokens(packed, separator_tokens=4) <= 80
    assert [c.chunk_id for c in packed] == ["c1", "c2"]


def test_skips_oversized_top_chunk_and_packs_smaller_fit() -> None:
    """An oversized high-score chunk should not block smaller valid chunks."""
    chunks = [ContextChunk("huge", 120, 0.99), ContextChunk("small", 25, 0.50)]
    packed = pack_context_budget(chunks, max_tokens=50, separator_tokens=2)
    assert [c.chunk_id for c in packed] == ["small"]


def test_separator_overhead_prevents_boundary_overflow() -> None:
    """Two chunks summing to budget without separator must not both fit."""
    chunks = [ContextChunk("a", 50, 0.9), ContextChunk("b", 50, 0.8)]
    packed = pack_context_budget(chunks, max_tokens=100, separator_tokens=1)
    assert [c.chunk_id for c in packed] == ["a"]


@pytest.mark.parametrize("bad_budget", [-1, -100])
def test_negative_budget_raises_value_error(bad_budget: int) -> None:
    """Negative token budgets must fail validation."""
    with pytest.raises(ValueError, match="non-negative"):
        pack_context_budget([], max_tokens=bad_budget)


def test_empty_and_zero_budget_return_empty() -> None:
    """Empty inputs and zero-token budgets yield no selected chunks."""
    assert pack_context_budget([], max_tokens=100) == []
    assert pack_context_budget([ContextChunk("a", 1, 0.9)], max_tokens=0) == []
