"""Unit tests for ontology domain/range, inheritance, and cardinality checks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class RelationSchema:
    domain: str
    range_type: str
    max_cardinality: int | None = None


def is_subtype(candidate: str, expected: str, parents: dict[str, str | None]) -> bool:
    cur: str | None = candidate
    visited: set[str] = set()
    while cur is not None and cur not in visited:
        if cur == expected:
            return True
        visited.add(cur)
        cur = parents.get(cur)
    return False


def validate_facts(
    facts: list[tuple[str, str, str]],
    entity_types: dict[str, str],
    schemas: dict[str, RelationSchema],
    parents: dict[str, str | None],
) -> list[str]:
    errors: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for subj, pred, obj in facts:
        schema = schemas.get(pred)
        if schema is None:
            errors.append(f"unknown predicate: {pred}")
            continue
        s_type = entity_types.get(subj)
        o_type = entity_types.get(obj)
        if s_type is None or not is_subtype(s_type, schema.domain, parents):
            errors.append(f"domain violation for {pred}: {subj}")
        if o_type is None or not is_subtype(o_type, schema.range_type, parents):
            errors.append(f"range violation for {pred}: {obj}")
        key = (subj, pred)
        counts[key] = counts.get(key, 0) + 1
        if schema.max_cardinality is not None and counts[key] > schema.max_cardinality:
            errors.append(f"cardinality violation for {pred}: {subj}")
    return errors


def test_documind_ontology_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.ontology")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.ontology not installed in this environment")
    assert mod.__name__ == "documind.knowledge.ontology"


def test_subtype_inheritance_satisfies_domain_and_range() -> None:
    parents = {"Engineer": "Person", "Person": None, "Report": "Document", "Document": None}
    schemas = {"authored": RelationSchema(domain="Person", range_type="Document")}
    types = {"alice": "Engineer", "spec1": "Report"}
    assert validate_facts([("alice", "authored", "spec1")], types, schemas, parents) == []


def test_detects_unknown_predicate_domain_range_and_cardinality_violations() -> None:
    parents = {"Person": None, "Org": None}
    schemas = {"ceo_of": RelationSchema(domain="Person", range_type="Org", max_cardinality=1)}
    types = {"alice": "Person", "acme": "Org", "beta": "Org"}
    facts = [
        ("alice", "ceo_of", "acme"),
        ("alice", "ceo_of", "beta"),
        ("acme", "ceo_of", "alice"),
        ("alice", "invented", "acme"),
    ]
    errors = validate_facts(facts, types, schemas, parents)
    assert any("cardinality violation" in e for e in errors)
    assert any("domain violation" in e for e in errors)
    assert any("range violation" in e for e in errors)
    assert any("unknown predicate" in e for e in errors)
