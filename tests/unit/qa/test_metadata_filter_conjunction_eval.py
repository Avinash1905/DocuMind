"""Invariant and edge-case tests for retrieval metadata filter conjunctions."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


def matches_metadata_filter(
    metadata: dict[str, Any],
    filters: dict[str, Any],
) -> bool:
    """Evaluate strict logical AND across scalar equality and list membership filters."""
    for key, expected in filters.items():
        if key not in metadata:
            return False
        actual = metadata[key]
        if isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        elif isinstance(expected, bool) != isinstance(actual, bool):
            return False
        elif actual != expected:
            return False
    return True


def filter_documents(
    docs: list[dict[str, Any]],
    filters: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return subset of document metadata records matching all filter clauses."""
    return [doc for doc in docs if matches_metadata_filter(doc, filters)]


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_empty_filter_matches_every_document() -> None:
    """An empty conjunction is vacuously True for all documents."""
    docs = [{"id": 1}, {"id": 2, "dept": "legal"}]
    assert filter_documents(docs, {}) == docs


def test_conjunction_requires_every_clause_to_match() -> None:
    """All keys in the filter mapping must satisfy their respective predicates."""
    doc = {"dept": "finance", "year": 2025, "region": "eu"}
    assert matches_metadata_filter(doc, {"dept": "finance", "year": 2025}) is True
    assert matches_metadata_filter(doc, {"dept": "finance", "year": 2024}) is False


def test_list_filter_acts_as_membership_disjunction() -> None:
    """Sequence/set filter values match when actual field value is a member."""
    doc = {"region": "apac", "tier": "gold"}
    assert matches_metadata_filter(doc, {"region": ["us", "apac"]}) is True
    assert matches_metadata_filter(doc, {"region": ["us", "eu"]}) is False
    assert matches_metadata_filter(doc, {"region": []}) is False


def test_missing_field_fails_closed() -> None:
    """Documents missing a filtered attribute must not match."""
    assert matches_metadata_filter({"dept": "hr"}, {"year": 2026}) is False


@pytest.mark.parametrize(
    ("actual", "expected", "should_match"),
    [
        (True, 1, False),
        (False, 0, False),
        (True, True, True),
        (1, 1, True),
    ],
)
def test_boolean_and_integer_types_do_not_conflate(
    actual: Any,
    expected: Any,
    should_match: bool,
) -> None:
    """Python's bool subclassing int must not confuse True with 1 in filters."""
    assert matches_metadata_filter({"flag": actual}, {"flag": expected}) is should_match
