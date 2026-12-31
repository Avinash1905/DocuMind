"""Unit tests for document-to-chunk-to-span provenance chain validation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ProvenanceNode:
    node_id: str
    kind: str
    parent_id: str | None = None


def trace_lineage(node_id: str, nodes: dict[str, ProvenanceNode]) -> list[ProvenanceNode]:
    chain: list[ProvenanceNode] = []
    visited: set[str] = set()
    cur: str | None = node_id
    while cur is not None:
        if cur in visited:
            raise ValueError(f"provenance cycle detected at {cur}")
        if cur not in nodes:
            raise KeyError(f"missing provenance parent: {cur}")
        visited.add(cur)
        node = nodes[cur]
        chain.append(node)
        cur = node.parent_id
    return chain


def find_orphans(nodes: dict[str, ProvenanceNode]) -> list[str]:
    return sorted(
        node.node_id
        for node in nodes.values()
        if node.parent_id is not None and node.parent_id not in nodes
    )


def test_documind_provenance_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.provenance")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.provenance not installed in this environment")
    assert mod.__name__ == "documind.knowledge.provenance"


def test_lineage_walks_span_chunk_document_order() -> None:
    nodes = {
        "doc1": ProvenanceNode("doc1", "document", None),
        "chk1": ProvenanceNode("chk1", "chunk", "doc1"),
        "spn1": ProvenanceNode("spn1", "span", "chk1"),
    }
    chain = trace_lineage("spn1", nodes)
    assert [(n.node_id, n.kind) for n in chain] == [
        ("spn1", "span"),
        ("chk1", "chunk"),
        ("doc1", "document"),
    ]


def test_missing_parent_raises_and_is_listed_as_orphan() -> None:
    nodes = {"chk2": ProvenanceNode("chk2", "chunk", "ghost_doc")}
    assert find_orphans(nodes) == ["chk2"]
    with pytest.raises(KeyError, match="ghost_doc"):
        trace_lineage("chk2", nodes)


def test_cycle_in_provenance_raises_value_error() -> None:
    nodes = {
        "a": ProvenanceNode("a", "chunk", "b"),
        "b": ProvenanceNode("b", "chunk", "a"),
    }
    with pytest.raises(ValueError, match="cycle"):
        trace_lineage("a", nodes)


def test_root_node_lineage_contains_only_itself() -> None:
    nodes = {"root": ProvenanceNode("root", "document", None)}
    assert trace_lineage("root", nodes) == [nodes["root"]]
    assert find_orphans(nodes) == []
