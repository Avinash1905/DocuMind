"""Unit tests for knowledge graph relation triple validation and merging."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_PRED_RE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class Triple:
    subject: str
    predicate: str
    obj: str
    confidence: float


def normalize_predicate(predicate: str) -> str:
    slug = _PRED_RE.sub("_", predicate.strip().lower()).strip("_")
    if not slug:
        raise ValueError("predicate must contain alphanumeric characters")
    return slug


def validate_triple(
    subject: str,
    predicate: str,
    obj: str,
    confidence: float,
    allow_self_loop: bool = False,
) -> Triple:
    subj = subject.strip()
    target = obj.strip()
    if not subj or not target:
        raise ValueError("subject and object must be non-empty")
    if not allow_self_loop and subj.casefold() == target.casefold():
        raise ValueError("self-loop triples are disallowed")
    pred = normalize_predicate(predicate)
    clamped = max(0.0, min(1.0, float(confidence)))
    return Triple(subject=subj, predicate=pred, obj=target, confidence=clamped)


def merge_triples(triples: list[Triple]) -> list[Triple]:
    best: dict[tuple[str, str, str], Triple] = {}
    for triple in triples:
        key = (triple.subject.casefold(), triple.predicate, triple.obj.casefold())
        existing = best.get(key)
        if existing is None or triple.confidence > existing.confidence:
            best[key] = triple
    return list(best.values())


def test_documind_relations_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.relations")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.relations not installed in this environment")
    assert mod.__name__ == "documind.knowledge.relations"


def test_predicate_normalization_converts_separators() -> None:
    assert normalize_predicate("  Works-For / Reports To ") == "works_for_reports_to"
    with pytest.raises(ValueError):
        normalize_predicate("   ---   ")


def test_confidence_is_clamped_to_unit_interval() -> None:
    low = validate_triple("Alice", "knows", "Bob", -0.4)
    high = validate_triple("Alice", "knows", "Bob", 1.7)
    assert low.confidence == 0.0
    assert high.confidence == 1.0


def test_self_loop_rejected_unless_allowed() -> None:
    with pytest.raises(ValueError, match="self-loop"):
        validate_triple("NodeA", "links to", "nodea", 0.8)
    allowed = validate_triple("NodeA", "links to", "NodeA", 0.8, allow_self_loop=True)
    assert allowed.subject == allowed.obj


def test_empty_endpoints_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        validate_triple("", "uses", "DocuMind", 0.5)
    with pytest.raises(ValueError, match="non-empty"):
        validate_triple("DocuMind", "uses", "   ", 0.5)


def test_merge_triples_keeps_highest_confidence_per_edge() -> None:
    t1 = validate_triple("Alice", "authored", "Report", 0.6)
    t2 = validate_triple("alice", "AUTHORED", "report", 0.92)
    t3 = validate_triple("Bob", "reviewed", "Report", 0.75)
    merged = merge_triples([t1, t2, t3])
    assert len(merged) == 2
    assert any(t.confidence == 0.92 and t.predicate == "authored" for t in merged)
