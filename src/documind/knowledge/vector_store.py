"""Thread-safe exact flat vector store with filtering and JSON persistence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import threading
from typing import Any

from documind.knowledge.base import (
    Chunk,
    FilterPredicate,
    IndexStats,
    SearchHit,
    l2_normalize,
)


@dataclass(slots=True)
class _VectorEntry:
    chunk: Chunk
    vector: list[float]


class FlatVectorStore:
    """Thread-safe in-memory exact cosine-similarity vector index."""

    def __init__(self, *, dimension: int | None = None, normalize: bool = True) -> None:
        self._dimension = dimension
        self._normalize = normalize
        self._lock = threading.RLock()
        self._entries: dict[str, _VectorEntry] = {}

    @property
    def dimension(self) -> int:
        with self._lock:
            return self._dimension or 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or overwrite chunk records paired with dense vectors."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return

        with self._lock:
            for chunk, raw_vec in zip(chunks, vectors):
                if self._dimension is None:
                    self._dimension = len(raw_vec)
                elif len(raw_vec) != self._dimension:
                    raise ValueError(
                        f"Vector dimension mismatch: expected {self._dimension}, got {len(raw_vec)}"
                    )
                stored_vec = l2_normalize(raw_vec) if self._normalize else [float(x) for x in raw_vec]
                self._entries[chunk.chunk_id] = _VectorEntry(chunk=chunk, vector=stored_vec)

    def get(self, chunk_id: str) -> Chunk | None:
        """Retrieve a stored `Chunk` by ID if present."""
        with self._lock:
            entry = self._entries.get(chunk_id)
            return entry.chunk if entry else None

    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks by ID and return the number of removed records."""
        removed = 0
        with self._lock:
            for cid in chunk_ids:
                if self._entries.pop(cid, None) is not None:
                    removed += 1
        return removed

    def delete_by_doc(self, doc_id: str) -> int:
        """Remove all vectors belonging to `doc_id`."""
        with self._lock:
            to_remove = [cid for cid, entry in self._entries.items() if entry.chunk.doc_id == doc_id]
            for cid in to_remove:
                del self._entries[cid]
            return len(to_remove)

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        """Return up to `top_k` nearest chunks ordered by descending similarity."""
        if top_k <= 0:
            return []

        with self._lock:
            if not self._entries:
                return []
            if self._dimension is not None and len(vector) != self._dimension:
                raise ValueError(
                    f"Query dimension mismatch: expected {self._dimension}, got {len(vector)}"
                )
            q_vec = l2_normalize(vector) if self._normalize else [float(x) for x in vector]

            heap: list[tuple[float, str, Chunk]] = []
            for cid, entry in self._entries.items():
                if filter_fn is not None and not filter_fn(entry.chunk.metadata):
                    continue
                score = sum(a * b for a, b in zip(q_vec, entry.vector))
                if min_score is not None and score < min_score:
                    continue
                item = (score, cid, entry.chunk)
                if len(heap) < top_k:
                    heapq.heappush(heap, item)
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, item)

        ranked = sorted(heap, key=lambda pair: (-pair[0], pair[1]))
        return [
            SearchHit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=round(float(score), 6),
                metadata=dict(chunk.metadata),
                source="vector",
                rank=idx,
            )
            for idx, (score, _, chunk) in enumerate(ranked, start=1)
        ]

    def all_chunks(self) -> list[Chunk]:
        """Return a snapshot list of all stored chunks."""
        with self._lock:
            return [entry.chunk for entry in self._entries.values()]

    def stats(self) -> IndexStats:
        """Return operational index counts and embedding dimensionality."""
        with self._lock:
            doc_ids = {entry.chunk.doc_id for entry in self._entries.values()}
            return IndexStats(
                document_count=len(doc_ids),
                chunk_count=len(self._entries),
                dimension=self._dimension or 0,
            )

    def save(self, path: str | Path) -> None:
        """Persist the vector store contents to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload: dict[str, Any] = {
                "dimension": self._dimension,
                "normalize": self._normalize,
                "entries": [
                    {
                        "chunk_id": entry.chunk.chunk_id,
                        "doc_id": entry.chunk.doc_id,
                        "text": entry.chunk.text,
                        "index": entry.chunk.index,
                        "start_char": entry.chunk.start_char,
                        "end_char": entry.chunk.end_char,
                        "metadata": entry.chunk.metadata,
                        "vector": entry.vector,
                    }
                    for entry in self._entries.values()
                ],
            }
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FlatVectorStore:
        """Restore a `FlatVectorStore` from a JSON snapshot created by `save()`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(dimension=payload.get("dimension"), normalize=bool(payload.get("normalize", True)))
        chunks: list[Chunk] = []
        vectors: list[list[float]] = []
        for item in payload.get("entries", []):
            chunks.append(
                Chunk(
                    chunk_id=item["chunk_id"],
                    doc_id=item["doc_id"],
                    text=item["text"],
                    index=int(item.get("index", 0)),
                    start_char=int(item.get("start_char", 0)),
                    end_char=int(item.get("end_char", 0)),
                    metadata=dict(item.get("metadata", {})),
                )
            )
            vectors.append([float(x) for x in item["vector"]])
        store.add(chunks, vectors)
        return store
