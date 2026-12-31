"""Thread-safe LRU/TTL cache, content-addressed disk cache, and SHA-256 hashing."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, ParamSpec, TypeVar

from documind.core.exceptions import CacheError

K = TypeVar("K")
V = TypeVar("V")
P = ParamSpec("P")
R = TypeVar("R")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str, *, encoding: str = "utf-8") -> str:
    """Return the SHA-256 digest of a UTF-8 encoded string."""
    return sha256_bytes(text.encode(encoding))


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file from disk and return its SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def content_fingerprint(*parts: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint across structured values."""
    encoded = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return sha256_text(encoded)


@dataclass
class CacheEntry(Generic[V]):
    """Internal cache value wrapper carrying expiration metadata."""

    value: V
    expires_at: float | None
    created_at: float


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache hit/miss/eviction counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int

    @property
    def hit_rate(self) -> float:
        """Return cache hit ratio in [0.0, 1.0]."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class LRUTTLCache(Generic[K, V]):
    """Thread-safe bounded LRU cache with optional per-entry TTL."""

    def __init__(
        self,
        max_size: int = 512,
        default_ttl_seconds: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if default_ttl_seconds is not None and default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be > 0 when specified")
        self.max_size = max_size
        self.default_ttl_seconds = default_ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._store: OrderedDict[K, CacheEntry[V]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _is_expired(self, entry: CacheEntry[V], now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def get(self, key: K, default: V | None = None) -> V | None:
        """Fetch an entry and promote it as most-recently used."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return default
            now = self._clock()
            if self._is_expired(entry, now):
                self._store.pop(key, None)
                self._expirations += 1
                self._misses += 1
                return default
            self._store.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: K, value: V, *, ttl_seconds: float | None = None) -> None:
        """Insert or update an entry, evicting the least-recently used if full."""
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        now = self._clock()
        expires_at = (now + ttl) if ttl is not None else None
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = CacheEntry(value=value, expires_at=expires_at, created_at=now)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def get_or_set(
        self,
        key: K,
        factory: Callable[[], V],
        *,
        ttl_seconds: float | None = None,
    ) -> V:
        """Return cached value or compute, store, and return it via factory."""
        with self._lock:
            sentinel = object()
            cached = self.get(key, default=sentinel)  # type: ignore[arg-type]
            if cached is not sentinel:
                return cached  # type: ignore[return-value]
            value = factory()
            self.set(key, value, ttl_seconds=ttl_seconds)
            return value

    def delete(self, key: K) -> bool:
        """Delete a key if present and return True if removed."""
        with self._lock:
            return self._store.pop(key, None) is not None

    def purge_expired(self) -> int:
        """Remove all expired entries and return the count purged."""
        now = self._clock()
        removed = 0
        with self._lock:
            for key in [k for k, entry in self._store.items() if self._is_expired(entry, now)]:
                self._store.pop(key, None)
                removed += 1
            self._expirations += removed
        return removed

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._store.clear()

    def stats(self) -> CacheStats:
        """Return current cache utilization and hit/miss counters."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._store),
                max_size=self.max_size,
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class DiskContentCache:
    """Content-addressed binary cache sharded by SHA-256 prefix on disk."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, digest: str) -> Path:
        if len(digest) < 4 or not all(ch in "0123456789abcdef" for ch in digest.lower()):
            raise CacheError(f"Invalid SHA-256 cache key: {digest!r}")
        normalized = digest.lower()
        return self.root_dir / normalized[:2] / normalized[2:4] / normalized

    def put(self, data: bytes) -> str:
        """Persist bytes atomically and return the SHA-256 content key."""
        digest = sha256_bytes(data)
        target = self._path_for(digest)
        if target.exists():
            return digest
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_")
            try:
                with os.fdopen(fd, "wb") as tmp_file:
                    tmp_file.write(data)
                os.replace(tmp_name, target)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        except OSError as exc:
            raise CacheError(f"Failed to write cache entry {digest}", cause=exc) from exc
        return digest

    def get(self, digest: str) -> bytes | None:
        """Read cached bytes by SHA-256 digest, or return None if absent."""
        target = self._path_for(digest)
        if not target.is_file():
            return None
        try:
            return target.read_bytes()
        except OSError as exc:
            raise CacheError(f"Failed to read cache entry {digest}", cause=exc) from exc

    def exists(self, digest: str) -> bool:
        """Return True if the digest exists on disk."""
        return self._path_for(digest).is_file()

    def delete(self, digest: str) -> bool:
        """Remove a cached object if present."""
        target = self._path_for(digest)
        if not target.is_file():
            return False
        target.unlink()
        return True


def memoize_ttl(
    ttl_seconds: float = 60.0,
    *,
    max_size: int = 256,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator caching function results in an LRUTTLCache keyed by arguments."""
    cache: LRUTTLCache[str, R] = LRUTTLCache(max_size=max_size, default_ttl_seconds=ttl_seconds)

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = content_fingerprint(func.__qualname__, args, kwargs)
            return cache.get_or_set(key, lambda: func(*args, **kwargs))

        wrapper.cache = cache  # type: ignore[attr-defined]
        return wrapper

    return decorator
