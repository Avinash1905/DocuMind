"""Incremental index compaction, deduplication, and metadata facet aggregation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import hashlib
from typing import Any

from documind.knowledge.base import Chunk, LexicalIndex, VectorIndex


@dataclass(slots=True)
class CompactionReport:
    """Summary of records inspected and pruned during index compaction."""

    inspected: int
    removed_tombstones: int
    removed_duplicates: int
    removed_stale_versions: int
    retained: int

    @property
    def total_removed(self) -> int:
        return self.removed_tombstones + self.removed_duplicates + self.removed_stale_versions


@dataclass(slots=True, frozen=True)
class FacetBucket:
    """Single aggregated facet value or numeric range bin."""

    value: str
    count: int


@dataclass(slots=True)
class FacetResult:
    """Facet aggregation output for a single metadata field."""

    field: str
    buckets: list[FacetBucket] = field(default_factory=list)
    total_matched: int = 0


def content_hash(text: str) -> str:
    """Compute a normalized SHA-256 fingerprint for deduplicating chunks."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class IndexCompactor:
    """Track tombstones and incrementally prune stale or duplicate chunks."""

    def __init__(
        self,
        *,
        vector_index: VectorIndex | None = None,
        lexical_index: LexicalIndex | None = None,
    ) -> None:
        self._vector_index = vector_index
        self._lexical_index = lexical_index
        self._tombstones: set[str] = set()

    def mark_deleted(self, chunk_ids: Iterable[str]) -> None:
        """Record chunk IDs as tombstones pending compaction."""
        self._tombstones.update(chunk_ids)

    @property
    def pending_tombstones(self) -> int:
        return len(self._tombstones)

    def compact(
        self,
        chunks: Sequence[Chunk],
        *,
        deduplicate: bool = True,
        version_key: str | None = None,
    ) -> CompactionReport:
        """Purge tombstones, duplicate text hashes, and superseded document versions."""
        latest_version: dict[str, Any] = {}
        if version_key is not None:
            for chunk in chunks:
                if version_key not in chunk.metadata:
                    continue
                ver = chunk.metadata[version_key]
                prev = latest_version.get(chunk.doc_id)
                if prev is None or ver > prev:
                    latest_version[chunk.doc_id] = ver

        removed_tombstones = 0
        removed_duplicates = 0
        removed_stale = 0
        to_delete: list[str] = []
        seen_hashes: set[str] = set()
        retained = 0

        for chunk in chunks:
            if chunk.chunk_id in self._tombstones:
                to_delete.append(chunk.chunk_id)
                removed_tombstones += 1
                continue

            if version_key is not None and chunk.doc_id in latest_version:
                ver = chunk.metadata.get(version_key)
                if ver is not None and ver < latest_version[chunk.doc_id]:
                    to_delete.append(chunk.chunk_id)
                    removed_stale += 1
                    continue

            if deduplicate:
                digest = content_hash(chunk.text)
                if digest in seen_hashes:
                    to_delete.append(chunk.chunk_id)
                    removed_duplicates += 1
                    continue
                seen_hashes.add(digest)

            retained += 1

        if to_delete:
            if self._vector_index is not None:
                self._vector_index.delete(to_delete)
            if self._lexical_index is not None:
                self._lexical_index.delete(to_delete)

        self._tombstones.difference_update(to_delete)

        return CompactionReport(
            inspected=len(chunks),
            removed_tombstones=removed_tombstones,
            removed_duplicates=removed_duplicates,
            removed_stale_versions=removed_stale,
            retained=retained,
        )


class FacetAggregator:
    """Compute categorical counts and numeric range facets over chunk metadata."""

    def aggregate(
        self,
        records: Sequence[dict[str, Any]],
        fields: Sequence[str],
        *,
        top_n: int = 10,
    ) -> dict[str, FacetResult]:
        """Count distinct values (including list elements) for each requested field."""
        output: dict[str, FacetResult] = {}
        for field_name in fields:
            counter: Counter[str] = Counter()
            matched = 0
            for meta in records:
                if field_name not in meta or meta[field_name] is None:
                    continue
                val = meta[field_name]
                matched += 1
                if isinstance(val, (list, tuple, set)):
                    for item in val:
                        counter[str(item)] += 1
                else:
                    counter[str(val)] += 1
            buckets = [
                FacetBucket(value=k, count=v)
                for k, v in counter.most_common(max(0, top_n))
            ]
            output[field_name] = FacetResult(field=field_name, buckets=buckets, total_matched=matched)
        return output

    def aggregate_ranges(
        self,
        records: Sequence[dict[str, Any]],
        field_name: str,
        boundaries: Sequence[float],
    ) -> FacetResult:
        """Bucket numeric metadata values into contiguous intervals defined by `boundaries`."""
        sorted_bounds = sorted(boundaries)
        if len(sorted_bounds) < 2:
            raise ValueError("boundaries must contain at least two numbers")

        labels = [
            f"{sorted_bounds[i]}..{sorted_bounds[i + 1]}"
            for i in range(len(sorted_bounds) - 1)
        ]
        counts = Counter({lbl: 0 for lbl in labels})
        matched = 0

        for meta in records:
            raw = meta.get(field_name)
            if not isinstance(raw, (int, float)) or isinstance(raw, bool):
                continue
            for idx in range(len(sorted_bounds) - 1):
                lo, hi = sorted_bounds[idx], sorted_bounds[idx + 1]
                is_last = idx == len(sorted_bounds) - 2
                if (lo <= raw < hi) or (is_last and lo <= raw <= hi):
                    counts[labels[idx]] += 1
                    matched += 1
                    break

        return FacetResult(
            field=field_name,
            buckets=[FacetBucket(value=lbl, count=counts[lbl]) for lbl in labels],
            total_matched=matched,
        )
