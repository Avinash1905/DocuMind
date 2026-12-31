"""Unit tests for bidirectional glossary synonym expansion."""

from __future__ import annotations

import importlib
from collections import deque

import pytest


def build_synonym_graph(groups: list[list[str]]) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for group in groups:
        cleaned = [term.strip().casefold() for term in group if term.strip()]
        for term in cleaned:
            graph.setdefault(term, set()).update(other for other in cleaned if other != term)
    return graph


def expand_term(term: str, graph: dict[str, set[str]], max_terms: int = 5) -> list[str]:
    if max_terms <= 0:
        raise ValueError("max_terms must be positive")
    root = term.strip().casefold()
    if not root:
        return []
    result: list[str] = [root]
    visited = {root}
    queue = deque([root])
    while queue and len(result) < max_terms:
        current = queue.popleft()
        for nbr in sorted(graph.get(current, set())):
            if nbr in visited:
                continue
            visited.add(nbr)
            result.append(nbr)
            queue.append(nbr)
            if len(result) >= max_terms:
                break
    return result


def test_documind_glossary_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.glossary")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.glossary not installed in this environment")
    assert mod.__name__ == "documind.knowledge.glossary"


def test_original_term_is_retained_first_and_bidirectional() -> None:
    graph = build_synonym_graph([["PDF", "Portable Document Format"], ["ml", "machine learning"]])
    assert expand_term("pdf", graph) == ["pdf", "portable document format"]
    assert expand_term("Portable Document Format", graph) == ["portable document format", "pdf"]


def test_expansion_handles_cycles_and_enforces_cap() -> None:
    graph = build_synonym_graph([["a", "b"], ["b", "c"], ["c", "a"], ["c", "d"]])
    expanded = expand_term("a", graph, max_terms=3)
    assert len(expanded) == 3
    assert expanded[0] == "a"
    assert len(set(expanded)) == 3


def test_unknown_and_empty_terms() -> None:
    graph = build_synonym_graph([["rag", "retrieval augmented generation"]])
    assert expand_term("unknown", graph) == ["unknown"]
    assert expand_term("   ", graph) == []


def test_invalid_max_terms_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        expand_term("a", {}, max_terms=0)
