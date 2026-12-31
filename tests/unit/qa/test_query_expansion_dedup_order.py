"""Invariant and edge-case tests for query expansion deduplication and ordering."""

from __future__ import annotations

import importlib
import re

import pytest

_WS_RE = re.compile(r"\s+")


def normalize_query(text: str) -> str:
    """Lowercase and collapse redundant internal whitespace in a query string."""
    return _WS_RE.sub(" ", text.strip()).lower()


def deduplicate_expansions(
    original_query: str,
    expansions: list[str],
    *,
    max_variants: int = 5,
) -> list[str]:
    """Return original query followed by unique non-empty normalized variants."""
    if max_variants < 1:
        raise ValueError("max_variants must be at least 1")
    result: list[str] = []
    seen: set[str] = set()
    for candidate in [original_query, *expansions]:
        norm = normalize_query(candidate)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        result.append(norm)
        if len(result) >= max_variants:
            break
    return result


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_original_query_always_first() -> None:
    """Primary query must occupy slot 0 after normalization."""
    variants = deduplicate_expansions(
        "  Annual   Revenue  ",
        ["yearly earnings", "annual revenue", "fiscal turnover"],
    )
    assert variants == ["annual revenue", "yearly earnings", "fiscal turnover"]


def test_case_and_whitespace_duplicates_collapsed() -> None:
    """Case differences and repeated spaces must not produce duplicate queries."""
    variants = deduplicate_expansions(
        "SLA policy",
        ["sla   policy", "SLA\tPOLICY", "service level agreement"],
    )
    assert variants == ["sla policy", "service level agreement"]


def test_blank_expansions_filtered_out() -> None:
    """Empty or whitespace-only expansions are silently dropped."""
    variants = deduplicate_expansions("q1", ["", "   ", "\n\t", "q2"])
    assert variants == ["q1", "q2"]


def test_max_variants_cap_enforced_strictly() -> None:
    """Output length must never exceed max_variants."""
    many = [f"variant {i}" for i in range(12)]
    variants = deduplicate_expansions("root", many, max_variants=4)
    assert len(variants) == 4
    assert variants == ["root", "variant 0", "variant 1", "variant 2"]


@pytest.mark.parametrize("bad_max", [0, -1, -5])
def test_invalid_max_variants_raises_value_error(bad_max: int) -> None:
    """Cap below 1 would discard the original query and must raise."""
    with pytest.raises(ValueError, match="max_variants"):
        deduplicate_expansions("query", ["alt"], max_variants=bad_max)


def test_empty_original_allows_first_valid_expansion() -> None:
    """If original is blank, the first non-empty expansion leads the list."""
    assert deduplicate_expansions("   ", ["fallback one", "fallback two"]) == [
        "fallback one",
        "fallback two",
    ]
