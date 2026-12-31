"""Unit tests for resolving conflicting knowledge claims with audit trails."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Claim:
    key: str
    value: str
    confidence: float
    timestamp: int
    source: str


def merge_claims(claims: list[Claim]) -> tuple[Claim, list[str]]:
    if not claims:
        raise ValueError("claims list must be non-empty")
    ordered = sorted(
        claims,
        key=lambda c: (c.confidence, c.timestamp, c.source),
        reverse=True,
    )
    winner = ordered[0]
    distinct_values = {c.value for c in claims}
    conflicts = sorted(v for v in distinct_values if v != winner.value)
    return winner, conflicts


def group_and_merge(claims: list[Claim]) -> dict[str, tuple[Claim, list[str]]]:
    buckets: dict[str, list[Claim]] = {}
    for claim in claims:
        buckets.setdefault(claim.key, []).append(claim)
    return {key: merge_claims(items) for key, items in buckets.items()}


def test_documind_merge_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.merge")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.merge not installed in this environment")
    assert mod.__name__ == "documind.knowledge.merge"


def test_highest_confidence_wins_and_logs_conflicts() -> None:
    claims = [
        Claim("hq", "Boston", 0.72, 200, "doc_a"),
        Claim("hq", "Seattle", 0.91, 100, "doc_b"),
        Claim("hq", "Austin", 0.65, 300, "doc_c"),
    ]
    winner, conflicts = merge_claims(claims)
    assert winner.value == "Seattle"
    assert conflicts == ["Austin", "Boston"]


def test_recency_breaks_confidence_ties() -> None:
    claims = [
        Claim("status", "beta", 0.85, 1000, "doc_a"),
        Claim("status", "ga", 0.85, 2000, "doc_b"),
    ]
    winner, conflicts = merge_claims(claims)
    assert winner.value == "ga"
    assert conflicts == ["beta"]


def test_unanimous_claims_produce_empty_conflict_list() -> None:
    claims = [
        Claim("lang", "python", 0.8, 10, "a"),
        Claim("lang", "python", 0.9, 20, "b"),
    ]
    winner, conflicts = merge_claims(claims)
    assert winner.value == "python"
    assert conflicts == []


def test_empty_claims_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        merge_claims([])


def test_group_and_merge_separates_keys() -> None:
    merged = group_and_merge(
        [
            Claim("k1", "v1", 0.9, 1, "s1"),
            Claim("k2", "v2", 0.7, 1, "s1"),
            Claim("k1", "v1_alt", 0.4, 2, "s2"),
        ]
    )
    assert set(merged) == {"k1", "k2"}
    assert merged["k1"][0].value == "v1"
    assert merged["k1"][1] == ["v1_alt"]
