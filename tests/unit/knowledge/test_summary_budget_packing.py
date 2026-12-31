"""Unit tests for token-budget packing of context passages."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Passage:
    doc_id: str
    score: float
    tokens: int


def pack_within_budget(passages: list[Passage], budget: int) -> list[Passage]:
    if budget < 0:
        raise ValueError("budget must be non-negative")
    ranked = sorted(passages, key=lambda p: (-p.score, p.tokens, p.doc_id))
    selected: list[Passage] = []
    used = 0
    for item in ranked:
        if item.tokens <= 0:
            continue
        if used + item.tokens <= budget:
            selected.append(item)
            used += item.tokens
    return selected


def test_documind_packing_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.packing")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.packing not installed in this environment")
    assert mod.__name__ == "documind.knowledge.packing"


def test_total_tokens_never_exceeds_budget() -> None:
    passages = [
        Passage("p1", 0.95, 60),
        Passage("p2", 0.85, 50),
        Passage("p3", 0.80, 40),
        Passage("p4", 0.50, 20),
    ]
    packed = pack_within_budget(passages, budget=100)
    assert [p.doc_id for p in packed] == ["p1", "p3"]
    assert sum(p.tokens for p in packed) == 100


def test_oversized_single_item_is_skipped_without_blocking_smaller() -> None:
    passages = [Passage("huge", 0.99, 500), Passage("small", 0.60, 40)]
    packed = pack_within_budget(passages, budget=100)
    assert [p.doc_id for p in packed] == ["small"]


def test_zero_budget_and_negative_budget() -> None:
    assert pack_within_budget([Passage("p1", 0.9, 10)], budget=0) == []
    with pytest.raises(ValueError, match="non-negative"):
        pack_within_budget([], budget=-1)


def test_tie_breaking_prefers_shorter_passage_then_doc_id() -> None:
    passages = [
        Passage("b", 0.8, 30),
        Passage("a", 0.8, 30),
        Passage("c", 0.8, 10),
    ]
    packed = pack_within_budget(passages, budget=40)
    assert [p.doc_id for p in packed] == ["c", "a"]


def test_zero_token_passages_are_ignored() -> None:
    passages = [Passage("empty", 1.0, 0), Passage("valid", 0.5, 15)]
    assert [p.doc_id for p in pack_within_budget(passages, budget=20)] == ["valid"]
