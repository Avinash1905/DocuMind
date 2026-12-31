"""Deterministic hashing and cached batch embedding providers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import struct
import threading

from documind.knowledge.base import EmbeddingProvider, l2_normalize, tokenize_terms


@dataclass(slots=True)
class EmbeddingCacheStats:
    """Cache utilization counters for `BatchEmbeddingProvider`."""

    hits: int
    misses: int
    size: int
    max_size: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class HashingEmbeddingProvider:
    """Stateless signed feature-hashing embedding generator using SHA-256."""

    def __init__(
        self,
        dimension: int = 256,
        *,
        include_bigrams: bool = True,
        char_ngram_range: tuple[int, int] | None = (3, 4),
        salt: str = "documind-v1",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self.include_bigrams = include_bigrams
        self.char_ngram_range = char_ngram_range
        self.salt = salt

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        """Encode a single string into an L2-normalized dense vector."""
        vec = [0.0] * self._dimension
        tokens = tokenize_terms(text, remove_stopwords=True, min_len=2)
        if not tokens:
            return vec

        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 1.0)
            if self.char_ngram_range is not None:
                lo, hi = self.char_ngram_range
                padded = f"<{tok}>"
                for n in range(lo, hi + 1):
                    if len(padded) < n:
                        continue
                    for idx in range(len(padded) - n + 1):
                        self._add_feature(vec, f"c:{padded[idx : idx + n]}", 0.35)

        if self.include_bigrams and len(tokens) > 1:
            for i in range(len(tokens) - 1):
                self._add_feature(vec, f"b:{tokens[i]}_{tokens[i + 1]}", 0.8)

        return l2_normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode multiple texts sequentially."""
        return [self.embed(text) for text in texts]

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.sha256(f"{self.salt}:{feature}".encode("utf-8")).digest()
        bucket, sign_word = struct.unpack_from("<II", digest)
        index = bucket % self._dimension
        sign = 1.0 if (sign_word & 1) == 0 else -1.0
        vec[index] += sign * weight


class BatchEmbeddingProvider:
    """Thread-safe batching and bounded-LRU cache wrapper around an `EmbeddingProvider`."""

    def __init__(
        self,
        backend: EmbeddingProvider,
        *,
        batch_size: int = 32,
        cache_size: int = 4096,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        self._backend = backend
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def dimension(self) -> int:
        return self._backend.dimension

    def embed(self, text: str) -> list[float]:
        """Embed a single text using the LRU cache when enabled."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts, batching only unique uncached entries."""
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_keys: list[str] = []
        missing_positions: dict[str, list[int]] = {}

        with self._lock:
            for idx, text in enumerate(texts):
                cached = self._cache.get(text) if self.cache_size > 0 else None
                if cached is not None:
                    self._cache.move_to_end(text)
                    self._hits += 1
                    results[idx] = list(cached)
                else:
                    self._misses += 1
                    if text not in missing_positions:
                        missing_keys.append(text)
                        missing_positions[text] = []
                    missing_positions[text].append(idx)

        computed: dict[str, list[float]] = {}
        for start in range(0, len(missing_keys), self.batch_size):
            batch = missing_keys[start : start + self.batch_size]
            vectors = self._backend.embed_batch(batch)
            if len(vectors) != len(batch):
                raise RuntimeError("Embedding backend returned mismatched batch size")
            for key, vec in zip(batch, vectors):
                computed[key] = list(vec)

        with self._lock:
            for key, vec in computed.items():
                for pos in missing_positions[key]:
                    results[pos] = list(vec)
                if self.cache_size > 0:
                    self._cache[key] = list(vec)
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)

        return [vec if vec is not None else [0.0] * self.dimension for vec in results]

    def cache_stats(self) -> EmbeddingCacheStats:
        """Return cache hit/miss and occupancy statistics."""
        with self._lock:
            return EmbeddingCacheStats(
                hits=self._hits,
                misses=self._misses,
                size=len(self._cache),
                max_size=self.cache_size,
            )

    def clear_cache(self) -> None:
        """Evict all cached vectors and reset telemetry counters."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
