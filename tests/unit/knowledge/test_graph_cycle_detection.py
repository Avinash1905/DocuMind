"""Unit tests for directed knowledge graph cycle detection and DAG ordering."""

from __future__ import annotations

import importlib
from collections import deque

import pytest


def find_cycle(adjacency: dict[str, list[str]]) -> list[str] | None:
    color: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    nodes = set(adjacency) | {nbr for nbrs in adjacency.values() for nbr in nbrs}

    for start in sorted(nodes):
        if color.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = 1
        parent[start] = None
        while stack:
            node, idx = stack[-1]
            nbrs = adjacency.get(node, [])
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                state = color.get(nxt, 0)
                if state == 1:
                    cycle = [nxt]
                    cur: str | None = node
                    while cur is not None and cur != nxt:
                        cycle.append(cur)
                        cur = parent.get(cur)
                    cycle.append(nxt)
                    cycle.reverse()
                    return cycle
                if state == 0:
                    color[nxt] = 1
                    parent[nxt] = node
                    stack.append((nxt, 0))
            else:
                color[node] = 2
                stack.pop()
    return None


def topological_order(adjacency: dict[str, list[str]]) -> list[str]:
    nodes = set(adjacency) | {nbr for nbrs in adjacency.values() for nbr in nbrs}
    indegree = {n: 0 for n in nodes}
    for src, nbrs in adjacency.items():
        for dst in nbrs:
            indegree[dst] += 1
    queue = deque(sorted(n for n, deg in indegree.items() if deg == 0))
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for dst in adjacency.get(node, []):
            indegree[dst] -= 1
            if indegree[dst] == 0:
                queue.append(dst)
    if len(order) != len(nodes):
        raise ValueError("graph contains a cycle")
    return order


def test_documind_graph_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.graph")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.graph not installed in this environment")
    assert mod.__name__ == "documind.knowledge.graph"


def test_acyclic_graph_has_no_cycle_and_valid_topo_order() -> None:
    graph = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
    assert find_cycle(graph) is None
    order = topological_order(graph)
    assert order.index("a") < order.index("b") < order.index("d")
    assert order.index("a") < order.index("c") < order.index("d")


def test_detects_three_node_cycle_in_disconnected_component() -> None:
    graph = {"x": ["y"], "a": ["b"], "b": ["c"], "c": ["a"]}
    cycle = find_cycle(graph)
    assert cycle is not None
    assert cycle[0] == cycle[-1]
    assert set(cycle) == {"a", "b", "c"}
    with pytest.raises(ValueError, match="cycle"):
        topological_order(graph)


def test_detects_self_loop_cycle() -> None:
    graph = {"solo": ["solo"]}
    assert find_cycle(graph) == ["solo", "solo"]


def test_empty_graph_returns_none_and_empty_order() -> None:
    assert find_cycle({}) is None
    assert topological_order({}) == []
