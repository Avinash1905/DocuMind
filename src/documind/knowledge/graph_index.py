"""In-memory document knowledge graph with multi-hop traversal and retrieval."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from documind.knowledge.base import SearchHit


@dataclass(slots=True)
class GraphNode:
    """Typed node representing a document, chunk, entity, or topic."""

    node_id: str
    node_type: str
    label: str
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class GraphEdge:
    """Weighted typed relationship between two graph nodes."""

    source: str
    target: str
    relation: str
    weight: float = 1.0


@dataclass(slots=True)
class SubgraphResult:
    """Bounded multi-hop neighborhood extracted around seed nodes."""

    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    distances: dict[str, int] = field(default_factory=dict)


class DocumentKnowledgeGraph:
    """Typed property graph supporting shortest-path and decayed hop retrieval."""

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._out_edges: dict[str, list[GraphEdge]] = defaultdict(list)
        self._in_edges: dict[str, list[GraphEdge]] = defaultdict(list)

    def add_node(self, node: GraphNode) -> None:
        """Insert or update a graph node."""
        self._nodes[node.node_id] = node

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return a node by ID if present."""
        return self._nodes.get(node_id)

    def add_edge(self, source: str, target: str, relation: str, *, weight: float = 1.0) -> GraphEdge:
        """Add a directed typed edge between two nodes."""
        if source not in self._nodes or target not in self._nodes:
            raise KeyError("Both source and target nodes must exist before adding an edge")
        edge = GraphEdge(source=source, target=target, relation=relation, weight=weight)
        self._out_edges[source].append(edge)
        self._in_edges[target].append(edge)
        return edge

    def neighbors(
        self,
        node_id: str,
        *,
        relations: set[str] | None = None,
        undirected: bool = True,
    ) -> list[tuple[GraphNode, GraphEdge]]:
        """Return adjacent nodes and connecting edges optionally filtered by relation."""
        if node_id not in self._nodes:
            return []
        result: list[tuple[GraphNode, GraphEdge]] = []
        for edge in self._out_edges.get(node_id, ()):
            if relations is not None and edge.relation not in relations:
                continue
            result.append((self._nodes[edge.target], edge))
        if undirected:
            for edge in self._in_edges.get(node_id, ()):
                if relations is not None and edge.relation not in relations:
                    continue
                result.append((self._nodes[edge.source], edge))
        return result

    def k_hop_subgraph(
        self,
        seed_ids: Sequence[str],
        *,
        max_hops: int = 2,
        relations: set[str] | None = None,
        undirected: bool = True,
    ) -> SubgraphResult:
        """Extract all nodes and edges within `max_hops` of `seed_ids`."""
        distances: dict[str, int] = {}
        queue: deque[str] = deque()
        for sid in seed_ids:
            if sid in self._nodes and sid not in distances:
                distances[sid] = 0
                queue.append(sid)

        seen_edges: set[GraphEdge] = set()
        while queue:
            current = queue.popleft()
            depth = distances[current]
            if depth >= max_hops:
                continue
            for neighbor, edge in self.neighbors(current, relations=relations, undirected=undirected):
                seen_edges.add(edge)
                if neighbor.node_id not in distances:
                    distances[neighbor.node_id] = depth + 1
                    queue.append(neighbor.node_id)

        nodes = [self._nodes[nid] for nid in distances]
        return SubgraphResult(nodes=nodes, edges=list(seen_edges), distances=distances)

    def shortest_path(self, start_id: str, end_id: str, *, undirected: bool = True) -> list[str]:
        """Compute an unweighted shortest path of node IDs between two nodes."""
        if start_id not in self._nodes or end_id not in self._nodes:
            return []
        if start_id == end_id:
            return [start_id]

        visited = {start_id}
        parent: dict[str, str] = {}
        queue: deque[str] = deque([start_id])

        while queue:
            current = queue.popleft()
            for neighbor, _ in self.neighbors(current, undirected=undirected):
                nid = neighbor.node_id
                if nid in visited:
                    continue
                visited.add(nid)
                parent[nid] = current
                if nid == end_id:
                    path = [end_id]
                    while path[-1] != start_id:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                queue.append(nid)
        return []

    def hop_retrieve(
        self,
        seed_ids: Sequence[str],
        *,
        max_hops: int = 2,
        decay: float = 0.5,
        target_types: set[str] | None = None,
        top_k: int = 10,
    ) -> list[SearchHit]:
        """Propagate activation weights from seed nodes and return top-k target hits."""
        if top_k <= 0 or not seed_ids:
            return []

        scores: dict[str, float] = {}
        frontier: dict[str, float] = {sid: 1.0 for sid in seed_ids if sid in self._nodes}
        for sid, val in frontier.items():
            scores[sid] = val

        for _ in range(max_hops):
            next_frontier: dict[str, float] = defaultdict(float)
            for nid, activation in frontier.items():
                for neighbor, edge in self.neighbors(nid, undirected=True):
                    propagated = activation * decay * edge.weight
                    if propagated <= 0.0:
                        continue
                    tid = neighbor.node_id
                    if propagated > next_frontier[tid]:
                        next_frontier[tid] = propagated
                    if propagated > scores.get(tid, 0.0):
                        scores[tid] = max(scores.get(tid, 0.0), propagated)
            frontier = next_frontier
            if not frontier:
                break

        candidates: list[tuple[str, float]] = []
        for nid, score in scores.items():
            node = self._nodes[nid]
            if target_types is not None and node.node_type not in target_types:
                continue
            candidates.append((nid, score))

        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        hits: list[SearchHit] = []
        for rank, (nid, score) in enumerate(candidates[:top_k], start=1):
            node = self._nodes[nid]
            hits.append(
                SearchHit(
                    chunk_id=node.node_id,
                    doc_id=str(node.metadata.get("doc_id", node.node_id)),
                    text=node.text or node.label,
                    score=round(score, 6),
                    metadata=dict(node.metadata),
                    source="graph",
                    rank=rank,
                )
            )
        return hits

    def node_count(self) -> int:
        return len(self._nodes)

    def edge_count(self) -> int:
        return sum(len(edges) for edges in self._out_edges.values())
