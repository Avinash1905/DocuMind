"""Thread-safe Okapi BM25 inverted index for lexical chunk retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
import threading

from documind.knowledge.base import (
    Chunk,
    FilterPredicate,
    IndexStats,
    SearchHit,
    tokenize_terms,
)


class BM25Index:
    """In-memory Okapi BM25 inverted index supporting updates and filtering."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._chunks: dict[str, Chunk] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_terms: dict[str, Counter[str]] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._total_length: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    def add(self, chunks: Sequence[Chunk]) -> None:
        """Index or replace a batch of chunks."""
        if not chunks:
            return
        with self._lock:
            for chunk in chunks:
                if chunk.chunk_id in self._chunks:
                    self._remove_unlocked(chunk.chunk_id)
                tokens = tokenize_terms(chunk.text, remove_stopwords=True, min_len=2)
                tf = Counter(tokens)
                self._chunks[chunk.chunk_id] = chunk
                self._doc_lengths[chunk.chunk_id] = len(tokens)
                self._doc_terms[chunk.chunk_id] = tf
                self._total_length += len(tokens)
                for term, freq in tf.items():
                    self._postings[term][chunk.chunk_id] = freq

    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks by ID and return the number removed."""
        removed = 0
        with self._lock:
            for cid in chunk_ids:
                if self._remove_unlocked(cid):
                    removed += 1
        return removed

    def delete_by_doc(self, doc_id: str) -> int:
        """Remove all indexed chunks associated with `doc_id`."""
        with self._lock:
            ids = [cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id]
            for cid in ids:
                self._remove_unlocked(cid)
            return len(ids)

    def _remove_unlocked(self, chunk_id: str) -> bool:
        if chunk_id not in self._chunks:
            return False
        del self._chunks[chunk_id]
        self._total_length -= self._doc_lengths.pop(chunk_id, 0)
        tf = self._doc_terms.pop(chunk_id, {})
        for term in tf:
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(chunk_id, None)
                if not posting:
                    del self._postings[term]
        return True

    def _idf(self, term: str, n_docs: int) -> float:
        df = len(self._postings.get(term, ()))
        if df == 0 or n_docs == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        filter_fn: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Rank indexed chunks against `query` using Okapi BM25."""
        if top_k <= 0:
            return []
        q_terms = tokenize_terms(query, remove_stopwords=True, min_len=2)
        if not q_terms:
            return []

        with self._lock:
            n_docs = len(self._chunks)
            if n_docs == 0:
                return []
            avgdl = self._total_length / max(n_docs, 1)
            scores: dict[str, float] = defaultdict(float)
            unique_terms = list(dict.fromkeys(q_terms))

            for term in unique_terms:
                posting = self._postings.get(term)
                if not posting:
                    continue
                idf = self._idf(term, n_docs)
                for cid, tf in posting.items():
                    if filter_fn is not None and not filter_fn(self._chunks[cid].metadata):
                        continue
                    dl = self._doc_lengths[cid]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1e-9)))
                    scores[cid] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)

            ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
            return [
                SearchHit(
                    chunk_id=cid,
                    doc_id=self._chunks[cid].doc_id,
                    text=self._chunks[cid].text,
                    score=round(float(score), 6),
                    metadata=dict(self._chunks[cid].metadata),
                    source="bm25",
                    rank=idx,
                )
                for idx, (cid, score) in enumerate(ranked, start=1)
            ]

    def explain(self, query: str, chunk_id: str) -> dict[str, float]:
        """Return per-term BM25 score contributions for a given chunk."""
        q_terms = list(dict.fromkeys(tokenize_terms(query, remove_stopwords=True, min_len=2)))
        with self._lock:
            if chunk_id not in self._chunks or not q_terms:
                return {}
            n_docs = len(self._chunks)
            avgdl = self._total_length / max(n_docs, 1)
            dl = self._doc_lengths[chunk_id]
            term_freqs = self._doc_terms[chunk_id]
            breakdown: dict[str, float] = {}
            for term in q_terms:
                tf = term_freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term, n_docs)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1e-9)))
                breakdown[term] = round(idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9), 6)
            return breakdown

    def all_chunks(self) -> list[Chunk]:
        """Return a snapshot list of all indexed chunks."""
        with self._lock:
            return list(self._chunks.values())

    def stats(self) -> IndexStats:
        """Return document, chunk, and vocabulary telemetry."""
        with self._lock:
            doc_ids = {c.doc_id for c in self._chunks.values()}
            avgdl = self._total_length / len(self._chunks) if self._chunks else 0.0
            return IndexStats(
                document_count=len(doc_ids),
                chunk_count=len(self._chunks),
                extra={"vocabulary_size": len(self._postings), "avg_doc_length": round(avgdl, 2)},
            )
