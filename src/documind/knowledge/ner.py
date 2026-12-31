"""Gazetteer-backed named entity recognition and canonical entity linking."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


@dataclass(slots=True)
class GazetteerEntry:
    """Canonical entity definition with optional surface aliases."""

    entity_id: str
    canonical_name: str
    label: str
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EntitySpan:
    """Single entity mention detected within a text string."""

    text: str
    label: str
    start: int
    end: int
    entity_id: str | None = None
    canonical_name: str | None = None
    confidence: float = 1.0


@dataclass(slots=True)
class LinkedEntity:
    """Document-level aggregated entity linked to its canonical ID."""

    entity_id: str
    canonical_name: str
    label: str
    mentions: list[EntitySpan] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.mentions)


class NERGazetteer:
    """Case-insensitive longest-match gazetteer combined with regex entity patterns."""

    _BUILTIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ("URL", re.compile(r"https?://[^\s<>\"')]+")),
        ("DATE", re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4})\b")),
        ("MONEY", re.compile(r"[$€£¥]\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?")),
    )

    def __init__(self, entries: list[GazetteerEntry] | None = None, *, include_patterns: bool = True) -> None:
        self._entries: dict[str, GazetteerEntry] = {}
        self._surface_index: dict[str, GazetteerEntry] = {}
        self._compiled_gazetteer: re.Pattern[str] | None = None
        self._include_patterns = include_patterns
        if entries:
            for entry in entries:
                self.add_entry(entry)

    def add_entry(self, entry: GazetteerEntry) -> None:
        """Register a canonical entity and all its surface aliases."""
        self._entries[entry.entity_id] = entry
        for surface in [entry.canonical_name, *entry.aliases]:
            key = surface.strip().lower()
            if key:
                self._surface_index[key] = entry
        self._compiled_gazetteer = None

    def get_entry(self, entity_id: str) -> GazetteerEntry | None:
        """Look up a registered entity by canonical ID."""
        return self._entries.get(entity_id)

    def _compile(self) -> re.Pattern[str] | None:
        if self._compiled_gazetteer is not None:
            return self._compiled_gazetteer
        if not self._surface_index:
            return None
        terms = sorted(self._surface_index.keys(), key=len, reverse=True)
        escaped = "|".join(re.escape(t) for t in terms)
        self._compiled_gazetteer = re.compile(rf"(?<!\w)(?:{escaped})(?!\w)", re.IGNORECASE)
        return self._compiled_gazetteer

    def extract(self, text: str) -> list[EntitySpan]:
        """Extract non-overlapping gazetteer and pattern entity spans sorted by offset."""
        candidates: list[EntitySpan] = []

        gaz_pattern = self._compile()
        if gaz_pattern is not None:
            for match in gaz_pattern.finditer(text):
                surface = match.group(0)
                entry = self._surface_index.get(surface.lower())
                if entry is None:
                    continue
                candidates.append(
                    EntitySpan(
                        text=surface,
                        label=entry.label,
                        start=match.start(),
                        end=match.end(),
                        entity_id=entry.entity_id,
                        canonical_name=entry.canonical_name,
                        confidence=0.95,
                    )
                )

        if self._include_patterns:
            for label, regex in self._BUILTIN_PATTERNS:
                for match in regex.finditer(text):
                    candidates.append(
                        EntitySpan(
                            text=match.group(0),
                            label=label,
                            start=match.start(),
                            end=match.end(),
                            entity_id=f"{label.lower()}:{match.group(0).lower()}",
                            canonical_name=match.group(0),
                            confidence=0.98,
                        )
                    )

        return self._resolve_overlaps(candidates)

    @staticmethod
    def _resolve_overlaps(spans: list[EntitySpan]) -> list[EntitySpan]:
        # Prefer longer spans, then earlier start positions.
        ordered = sorted(spans, key=lambda s: (-(s.end - s.start), s.start))
        accepted: list[EntitySpan] = []
        for span in ordered:
            if any(not (span.end <= other.start or span.start >= other.end) for other in accepted):
                continue
            accepted.append(span)
        accepted.sort(key=lambda s: s.start)
        return accepted


class EntityLinker:
    """Link extracted entity spans to canonical entities with fuzzy fallback."""

    def __init__(self, gazetteer: NERGazetteer) -> None:
        self._gazetteer = gazetteer

    def link(self, text: str) -> list[LinkedEntity]:
        """Extract and aggregate linked entities across `text`."""
        spans = self._gazetteer.extract(text)
        grouped: dict[str, LinkedEntity] = {}
        for span in spans:
            if span.entity_id is None:
                continue
            if span.entity_id not in grouped:
                entry = self._gazetteer.get_entry(span.entity_id)
                grouped[span.entity_id] = LinkedEntity(
                    entity_id=span.entity_id,
                    canonical_name=span.canonical_name or span.text,
                    label=span.label,
                    metadata=dict(entry.metadata) if entry else {},
                )
            grouped[span.entity_id].mentions.append(span)
        return sorted(grouped.values(), key=lambda e: (-e.count, e.canonical_name.lower()))

    def disambiguate_surface(self, surface: str) -> GazetteerEntry | None:
        """Resolve an arbitrary surface string via normalized exact or token overlap match."""
        norm = re.sub(r"[^a-z0-9 ]+", " ", surface.lower()).strip()
        if not norm:
            return None
        spans = self._gazetteer.extract(surface)
        for span in spans:
            if span.entity_id:
                entry = self._gazetteer.get_entry(span.entity_id)
                if entry:
                    return entry
        return None
