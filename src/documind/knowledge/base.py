"""Core dataclasses, protocols, and vector/text utilities for knowledge indexing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any, Protocol, runtime_checkable

FilterPredicate = Callable[[dict[str, Any]], bool]

_TERM_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_DEFAULT_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "their", "this", "to", "was", "were", "will", "with",
    }
)


@dataclass(slots=True)
class DocumentRecord:
    """Raw document submitted to chunking, enrichment, or classification."""

    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """Indexed text segment linked back to a parent document."""

    chunk_id: str
    doc_id: str
    text: str
    index: int
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    @property
    def char_length(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class SearchHit:
    """Single ranked retrieval result returned by an index or retriever."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"
    rank: int = 0


@dataclass(slots=True)
class IndexStats:
    """Operational telemetry snapshot for a lexical or vector index."""

    document_count: int
    chunk_count: int
    dimension: int = 0
    deleted_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Chunker(Protocol):
    """Split a `DocumentRecord` into ordered `Chunk` segments."""

    def chunk(self, document: DocumentRecord) -> list[Chunk]:
        """Return ordered chunks derived from `document`."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Encode strings into dense fixed-dimension float vectors."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors."""
        ...

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple text strings in order."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Query an index for top-k relevant `SearchHit` results."""

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Retrieve up to `top_k` hits matching `query`."""
        ...


@runtime_checkable
class VectorIndex(Protocol):
    """Store and search dense embeddings associated with chunks."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or update chunk vectors."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Remove chunks by ID and return count removed."""
        ...

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Return top-k nearest neighbors for `vector`."""
        ...


@runtime_checkable
class LexicalIndex(Protocol):
    """Keyword/term-based inverted index supporting deletion and search."""

    def add(self, chunks: Sequence[Chunk]) -> None:
        """Index a sequence of chunks."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks by ID and return count removed."""
        ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Return top-k lexical matches for `query`."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Reorder candidate hits for improved precision or diversity."""

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Return reordered hits truncated to `top_k` if specified."""
        ...


def tokenize_terms(text: str, *, remove_stopwords: bool = True, min_len: int = 2) -> list[str]:
    """Lowercase alphanumeric tokenizer with optional stopword filtering."""
    tokens = [tok.lower() for tok in _TERM_RE.findall(text)]
    if min_len > 1:
        tokens = [t for t in tokens if len(t) >= min_len]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _DEFAULT_STOPWORDS]
    return tokens


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return a unit-length copy of `vector`, preserving zeros if norm is zero."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(x) / norm for x in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))
