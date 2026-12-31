"""Unit tests for structured metadata filter predicate evaluation."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


def matches_filter(record: dict[str, Any], expr: dict[str, Any]) -> bool:
    if not expr:
        return True
    if "and" in expr:
        return all(matches_filter(record, sub) for sub in expr["and"])
    if "or" in expr:
        return any(matches_filter(record, sub) for sub in expr["or"])
    if "not" in expr:
        return not matches_filter(record, expr["not"])
    field = expr["field"]
    if field not in record:
        return False
    value = record[field]
    op = expr["op"]
    target = expr["value"]
    if op == "eq":
        return value == target
    if op == "in":
        return isinstance(target, (list, tuple, set)) and value in target
    if op == "gte":
        return isinstance(value, (int, float)) and isinstance(target, (int, float)) and value >= target
    if op == "lte":
        return isinstance(value, (int, float)) and isinstance(target, (int, float)) and value <= target
    raise ValueError(f"unsupported operator: {op}")


def test_documind_filtering_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.filtering")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.filtering not installed in this environment")
    assert mod.__name__ == "documind.knowledge.filtering"


def test_empty_filter_matches_every_record() -> None:
    assert matches_filter({"doc_id": "1"}, {})
    assert matches_filter({}, {})


def test_eq_in_and_numeric_range_operators() -> None:
    rec = {"tenant": "acme", "year": 2025, "kind": "pdf"}
    assert matches_filter(rec, {"field": "tenant", "op": "eq", "value": "acme"})
    assert matches_filter(rec, {"field": "kind", "op": "in", "value": ["pdf", "html"]})
    assert matches_filter(rec, {"field": "year", "op": "gte", "value": 2024})
    assert not matches_filter(rec, {"field": "year", "op": "lte", "value": 2024})


def test_boolean_combinators_and_or_not() -> None:
    rec = {"dept": "legal", "confidential": True, "year": 2026}
    expr = {
        "and": [
            {"or": [{"field": "dept", "op": "eq", "value": "eng"}, {"field": "dept", "op": "eq", "value": "legal"}]},
            {"field": "year", "op": "gte", "value": 2025},
            {"not": {"field": "confidential", "op": "eq", "value": False}},
        ]
    }
    assert matches_filter(rec, expr)


def test_missing_field_and_type_mismatch_fail_safely() -> None:
    assert not matches_filter({}, {"field": "year", "op": "eq", "value": 2025})
    assert not matches_filter({"year": "2025"}, {"field": "year", "op": "gte", "value": 2020})


def test_unsupported_operator_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported operator"):
        matches_filter({"a": 1}, {"field": "a", "op": "regex", "value": ".*"})
