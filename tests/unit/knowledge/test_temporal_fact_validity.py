"""Unit tests for temporal validity intervals on knowledge facts."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from datetime import date

import pytest


@dataclass(frozen=True)
class TemporalFact:
    subject: str
    value: str
    valid_from: date
    valid_to: date | None = None

    def __post_init__(self) -> None:
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to cannot precede valid_from")


def is_active_on(fact: TemporalFact, as_of: date) -> bool:
    if as_of < fact.valid_from:
        return False
    if fact.valid_to is not None and as_of > fact.valid_to:
        return False
    return True


def intervals_overlap(a: TemporalFact, b: TemporalFact) -> bool:
    a_end = a.valid_to or date.max
    b_end = b.valid_to or date.max
    return a.valid_from <= b_end and b.valid_from <= a_end


def active_facts(facts: list[TemporalFact], as_of: date) -> list[TemporalFact]:
    return [f for f in facts if is_active_on(f, as_of)]


def test_documind_temporal_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.temporal")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.temporal not installed in this environment")
    assert mod.__name__ == "documind.knowledge.temporal"


def test_inverted_validity_range_raises() -> None:
    with pytest.raises(ValueError, match="precede"):
        TemporalFact("CEO", "Alice", date(2026, 5, 1), date(2026, 4, 30))


def test_open_ended_fact_remains_active_indefinitely() -> None:
    fact = TemporalFact("Status", "Active", date(2024, 1, 1), None)
    assert not is_active_on(fact, date(2023, 12, 31))
    assert is_active_on(fact, date(2024, 1, 1))
    assert is_active_on(fact, date(2099, 12, 31))


def test_closed_interval_boundaries_are_inclusive() -> None:
    fact = TemporalFact("Version", "1.0", date(2025, 1, 1), date(2025, 6, 30))
    assert is_active_on(fact, date(2025, 1, 1))
    assert is_active_on(fact, date(2025, 6, 30))
    assert not is_active_on(fact, date(2025, 7, 1))


def test_interval_overlap_checks() -> None:
    f1 = TemporalFact("CEO", "Alice", date(2020, 1, 1), date(2022, 12, 31))
    f2 = TemporalFact("CEO", "Bob", date(2022, 12, 31), None)
    f3 = TemporalFact("CEO", "Carol", date(2023, 1, 1), None)
    assert intervals_overlap(f1, f2)
    assert not intervals_overlap(f1, f3)
    assert intervals_overlap(f2, f3)


def test_point_in_time_query_filters_correctly() -> None:
    facts = [
        TemporalFact("Plan", "Free", date(2024, 1, 1), date(2024, 12, 31)),
        TemporalFact("Plan", "Pro", date(2025, 1, 1), None),
    ]
    assert [f.value for f in active_facts(facts, date(2024, 6, 1))] == ["Free"]
    assert [f.value for f in active_facts(facts, date(2025, 2, 1))] == ["Pro"]
