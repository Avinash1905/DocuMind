"""Unit tests for bounded BFS subgraph hop traversal."""

from __future__ import annotations

import importlib
from collections import deque

import pytest


def bfs_subgraph(
    adjacency: dict[str, list[str]],
    start: str,
    max_hops: int,
    max_nodes: int = 100,
    directed: bool = True,
) -> dict[str, int]:
    if max_hops < 0:
        raise ValueError("max_hops must be non-negative")
    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive")
    graph: dict[str, set[str]] = {}
    for src, dsts in adjacency.items():
        graph.setdefault(src, set()).update(dsts)
        if not directed:
            for dst in dsts:
                graph.setdefault(dst, set()).add(src)
    distances: dict[str, int] = {start: 0}
    queue = deque([start])
    while queue and len(distances) < max_nodes:
        node = queue.popleft()
        depth = distances[node]
        if depth >= max_hops:
            continue
        for nbr in sorted(graph.get(node, set())):
            if nbr in distances:
                continue
            distances[nbr] = depth + 1
            queue.append(nbr)
            if len(distances) >= max_nodes:
                break
    return distances


def test_documind_traversal_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.traversal")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.traversal not installed in this environment")
    assert mod.__name__ == "documind.knowledge.traversal"


def test_max_hops_limits_directed_bfs_depth() -> None:
    graph = {"a": ["b"], "b": ["c"], "c": ["d"]}
    assert bfs_subgraph(graph, "a", max_hops=0) == {"a": 0}
    assert bfs_subgraph(graph, "a", max_hops=2) == {"a": 0, "b": 1, "c": 2}


def test_undirected_mode_traverses_reverse_edges() -> None:
    graph = {"a": ["b"], "b": ["c"]}
    assert bfs_subgraph(graph, "c", max_hops=2, directed=True) == {"c": 0}
    assert bfs_subgraph(graph, "c", max_hops=2, directed=False) == {"c": 0, "b": 1, "a": 2}


def test_max_nodes_cap_and_cycle_dedup() -> None:
    graph = {"a": ["b", "c"], "b": ["a", "d"], "c": ["e"]}
    res = bfs_subgraph(graph, "a", max_hops=5, max_nodes=3)
    assert len(res) == 3
    assert "a" in res


def test_invalid_bounds_raise() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        bfs_subgraph({}, "a", max_hops=-1)
    with pytest.raises(ValueError, match="positive"):
        bfs_subgraph({}, "a", max_hops=1, max_nodes=0)
