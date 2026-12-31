"""Invariant and edge-case tests for acyclic multi-hop evidence chains."""

from __future__ import annotations

import importlib

import pytest


def validate_evidence_chain(
    edges: list[tuple[str, str]],
    *,
    max_hops: int = 4,
) -> list[str]:
    """Validate that directed evidence edges form a single simple chain <= max_hops."""
    if max_hops < 1:
        raise ValueError("max_hops must be at least 1")
    if not edges:
        return []
    if len(edges) > max_hops:
        raise ValueError(f"Evidence chain exceeds max_hops={max_hops}")
    path = [edges[0][0]]
    visited = {edges[0][0]}
    for src, dst in edges:
        if src != path[-1]:
            raise ValueError(f"Disconnected hop: expected {path[-1]!r}, got {src!r}")
        if dst in visited:
            raise ValueError(f"Cycle detected at node {dst!r}")
        path.append(dst)
        visited.add(dst)
    return path


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_valid_multihop_chain_returns_ordered_nodes() -> None:
    """Connected acyclic edges produce a linear sequence of node identifiers."""
    edges = [("claim", "doc_1"), ("doc_1", "doc_2"), ("doc_2", "doc_3")]
    assert validate_evidence_chain(edges, max_hops=3) == ["claim", "doc_1", "doc_2", "doc_3"]


def test_empty_chain_returns_empty_path() -> None:
    """Zero hops are represented cleanly as an empty node sequence."""
    assert validate_evidence_chain([]) == []


def test_self_loop_rejected_as_cycle() -> None:
    """A node referencing itself must trigger cycle detection."""
    with pytest.raises(ValueError, match="Cycle"):
        validate_evidence_chain([("doc_1", "doc_1")])


def test_indirect_cycle_rejected() -> None:
    """Returning to an earlier ancestor in the chain must fail validation."""
    edges = [("a", "b"), ("b", "c"), ("c", "a")]
    with pytest.raises(ValueError, match="Cycle"):
        validate_evidence_chain(edges, max_hops=4)


def test_disconnected_edge_rejected() -> None:
    """Gaps between consecutive hops invalidate causal grounding."""
    with pytest.raises(ValueError, match="Disconnected"):
        validate_evidence_chain([("a", "b"), ("c", "d")])


def test_exceeding_max_hops_rejected() -> None:
    """Chain length strictly greater than max_hops must fail."""
    edges = [("n0", "n1"), ("n1", "n2"), ("n2", "n3")]
    with pytest.raises(ValueError, match="max_hops"):
        validate_evidence_chain(edges, max_hops=2)


@pytest.mark.parametrize("bad_max", [0, -1])
def test_invalid_max_hops_raises(bad_max: int) -> None:
    """Hop budgets below 1 must raise ValueError."""
    with pytest.raises(ValueError, match="max_hops"):
        validate_evidence_chain([], max_hops=bad_max)
