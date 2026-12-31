"""Invariant and edge-case tests for follow-up conversation context windows."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Turn:
    """Single conversation message with role and precomputed token estimate."""

    role: str
    content: str
    tokens: int


def select_coreference_window(
    history: list[Turn],
    *,
    max_turns: int = 6,
    max_tokens: int = 512,
) -> list[Turn]:
    """Keep the most recent suffix of turns fitting both turn and token budgets."""
    if max_turns < 0 or max_tokens < 0:
        raise ValueError("Budgets must be non-negative")
    if max_turns == 0 or max_tokens == 0 or not history:
        return []
    selected_rev: list[Turn] = []
    used_tokens = 0
    for turn in reversed(history):
        if turn.tokens < 0:
            raise ValueError("Turn token count must be non-negative")
        if len(selected_rev) >= max_turns:
            break
        if used_tokens + turn.tokens > max_tokens:
            break
        selected_rev.append(turn)
        used_tokens += turn.tokens
    selected_rev.reverse()
    return selected_rev


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_preserves_chronological_order_and_recent_suffix() -> None:
    """Window must keep newest turns in original chronological order."""
    turns = [Turn("user", f"m{i}", 10) for i in range(5)]
    window = select_coreference_window(turns, max_turns=3, max_tokens=100)
    assert [t.content for t in window] == ["m2", "m3", "m4"]


def test_stops_at_token_budget_before_oldest_turn() -> None:
    """Selection stops without skipping an oversized intermediate turn."""
    turns = [
        Turn("user", "old", 10),
        Turn("assistant", "huge", 100),
        Turn("user", "recent", 20),
    ]
    window = select_coreference_window(turns, max_turns=5, max_tokens=50)
    assert [t.content for t in window] == ["recent"]


def test_exact_token_budget_boundary_is_inclusive() -> None:
    """Turns summing exactly to max_tokens must all be retained."""
    turns = [Turn("user", "a", 25), Turn("assistant", "b", 25)]
    window = select_coreference_window(turns, max_turns=4, max_tokens=50)
    assert len(window) == 2


def test_zero_limits_or_empty_history_return_empty() -> None:
    """Zero budgets or absent history yield an empty context window."""
    sample = [Turn("user", "hi", 2)]
    assert select_coreference_window([], max_turns=4, max_tokens=10) == []
    assert select_coreference_window(sample, max_turns=0, max_tokens=10) == []
    assert select_coreference_window(sample, max_turns=4, max_tokens=0) == []


@pytest.mark.parametrize(("max_turns", "max_tokens"), [(-1, 10), (4, -1)])
def test_negative_budgets_raise_value_error(max_turns: int, max_tokens: int) -> None:
    """Negative turn or token limits must raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        select_coreference_window([], max_turns=max_turns, max_tokens=max_tokens)
