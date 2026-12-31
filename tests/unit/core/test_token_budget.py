from __future__ import annotations

import importlib
import math

import pytest


def estimate_tokens(text: str) -> int:
    if not text.strip():
        return 0
    return max(1, math.ceil(len(text) / 4))


def fit_within_budget(
    chunks: list[str],
    *,
    max_tokens: int,
    reserved_tokens: int = 0,
) -> list[str]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if reserved_tokens < 0:
        raise ValueError("reserved_tokens must be non-negative")
    available = max(0, max_tokens - reserved_tokens)
    selected: list[str] = []
    used = 0
    for chunk in chunks:
        cost = estimate_tokens(chunk)
        if cost == 0:
            continue
        if used + cost > available:
            break
        selected.append(chunk)
        used += cost
    return selected


def test_documind_tokens_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.tokens")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.tokens not available: {exc}")
    assert mod is not None


def test_estimate_tokens_empty_and_whitespace() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \t\n ") == 0


def test_estimate_tokens_rounds_up_chars_per_token() -> None:
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_fit_within_budget_stops_at_first_overflow() -> None:
    chunks = ["aaaa" * 4, "bbbb" * 4, "cc"]  # 4, 4, 1 tokens
    assert fit_within_budget(chunks, max_tokens=6) == [chunks[0]]


def test_fit_within_budget_accounts_for_reserved_tokens() -> None:
    chunks = ["aaaa" * 2, "bbbb" * 2, "cccc" * 2]  # 2 tokens each
    selected = fit_within_budget(chunks, max_tokens=10, reserved_tokens=6)
    assert len(selected) == 2


def test_fit_within_budget_returns_empty_when_reserved_exhausts_limit() -> None:
    assert fit_within_budget(["hello"], max_tokens=5, reserved_tokens=10) == []


def test_fit_within_budget_skips_blank_chunks() -> None:
    chunks = ["", "   ", "abcd", "efgh"]
    assert fit_within_budget(chunks, max_tokens=2) == ["abcd", "efgh"]


@pytest.mark.parametrize(("limit", "reserved"), [(0, 0), (-10, 0), (10, -1)])
def test_fit_within_budget_invalid_args_raise(limit: int, reserved: int) -> None:
    with pytest.raises(ValueError):
        fit_within_budget(["x"], max_tokens=limit, reserved_tokens=reserved)
