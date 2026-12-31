"""Inline citation parsing, grounding scoring, and verification reports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

_CITE_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "in",
        "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to",
        "was", "were", "will", "with",
    }
)


@dataclass(frozen=True)
class SourcePassage:
    """Reference passage indexed by 1-based inline citation number."""

    index: int
    chunk_id: str
    text: str
    document_id: str = ""
    title: str = ""


@dataclass(frozen=True)
class CitationMatch:
    """Grounding evaluation for a single inline citation inside a sentence."""

    sentence: str
    citation_index: int
    chunk_id: str | None
    grounding_score: float
    supported: bool
    matched_terms: tuple[str, ...]
    best_snippet: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Summary of citation integrity and grounding for a complete answer."""

    answer: str
    citations: tuple[CitationMatch, ...]
    dangling_indices: tuple[int, ...]
    uncited_sentences: tuple[str, ...]
    coverage_ratio: float
    grounding_ratio: float

    @property
    def is_valid(self) -> bool:
        """True when no citations dangle and all cited claims are grounded."""
        return not self.dangling_indices and all(c.supported for c in self.citations)


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) > 2 and tok.lower() not in _STOPWORDS
    }


def extract_citation_indices(text: str) -> list[int]:
    """Extract all integer inline citation markers like ``[1]`` or ``[1, 3]``."""
    indices: list[int] = []
    for match in _CITE_GROUP_RE.finditer(text):
        for raw in match.group(1).split(","):
            raw = raw.strip()
            if raw.isdigit():
                indices.append(int(raw))
    return indices


def strip_citations(text: str) -> str:
    """Remove inline citation markers and normalize spacing."""
    cleaned = _CITE_GROUP_RE.sub("", text)
    return " ".join(cleaned.split())


def split_sentences(text: str) -> list[str]:
    """Split prose into non-empty trimmed sentences."""
    return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]


def _best_matching_snippet(claim_tokens: set[str], source_text: str) -> tuple[float, tuple[str, ...], str]:
    if not claim_tokens:
        return 1.0, (), ""
    candidates = split_sentences(source_text) or [source_text]
    best_score = 0.0
    best_terms: tuple[str, ...] = ()
    best_snippet = ""

    for candidate in candidates:
        cand_tokens = _content_tokens(candidate)
        overlap = sorted(claim_tokens & cand_tokens)
        score = len(overlap) / len(claim_tokens)
        if score > best_score:
            best_score = score
            best_terms = tuple(overlap)
            best_snippet = candidate

    # Fall back to whole-passage coverage for cross-sentence paraphrases.
    full_overlap = sorted(claim_tokens & _content_tokens(source_text))
    full_score = len(full_overlap) / len(claim_tokens)
    if full_score > best_score:
        best_score = full_score
        best_terms = tuple(full_overlap)
        best_snippet = candidates[0][:240]

    return round(best_score, 4), best_terms, best_snippet


class CitationVerifier:
    """Verify inline ``[n]`` citations against supplied source passages."""

    def __init__(self, *, support_threshold: float = 0.45) -> None:
        if not 0.0 <= support_threshold <= 1.0:
            raise ValueError("support_threshold must be within [0, 1]")
        self.support_threshold = support_threshold

    def verify(
        self,
        answer: str,
        sources: Sequence[SourcePassage] | Mapping[int, SourcePassage],
    ) -> VerificationReport:
        """Evaluate citation coverage, dangling markers, and lexical grounding."""
        source_map: dict[int, SourcePassage] = (
            dict(sources)
            if isinstance(sources, Mapping)
            else {src.index: src for src in sources}
        )
        sentences = split_sentences(answer)
        matches: list[CitationMatch] = []
        dangling: set[int] = set()
        uncited: list[str] = []
        cited_sentence_count = 0

        for sentence in sentences:
            indices = extract_citation_indices(sentence)
            if not indices:
                if _content_tokens(sentence):
                    uncited.append(sentence)
                continue
            cited_sentence_count += 1
            claim_tokens = _content_tokens(strip_citations(sentence))
            seen: set[int] = set()
            for idx in indices:
                if idx in seen:
                    continue
                seen.add(idx)
                passage = source_map.get(idx)
                if passage is None:
                    dangling.add(idx)
                    matches.append(
                        CitationMatch(
                            sentence=sentence,
                            citation_index=idx,
                            chunk_id=None,
                            grounding_score=0.0,
                            supported=False,
                            matched_terms=(),
                        )
                    )
                    continue
                score, terms, snippet = _best_matching_snippet(claim_tokens, passage.text)
                matches.append(
                    CitationMatch(
                        sentence=sentence,
                        citation_index=idx,
                        chunk_id=passage.chunk_id,
                        grounding_score=score,
                        supported=score >= self.support_threshold,
                        matched_terms=terms,
                        best_snippet=snippet,
                    )
                )

        substantial = cited_sentence_count + len(uncited)
        coverage = cited_sentence_count / substantial if substantial else 1.0
        grounding = (
            sum(1 for item in matches if item.supported) / len(matches) if matches else 0.0
        )
        return VerificationReport(
            answer=answer,
            citations=tuple(matches),
            dangling_indices=tuple(sorted(dangling)),
            uncited_sentences=tuple(uncited),
            coverage_ratio=round(coverage, 4),
            grounding_ratio=round(grounding, 4),
        )

    def auto_cite(
        self,
        answer: str,
        sources: Sequence[SourcePassage],
        *,
        min_score: float = 0.35,
    ) -> str:
        """Append best-matching ``[n]`` markers to uncited sentences when grounded."""
        annotated: list[str] = []
        for sentence in split_sentences(answer):
            if extract_citation_indices(sentence):
                annotated.append(sentence)
                continue
            claim_tokens = _content_tokens(sentence)
            best_idx: int | None = None
            best_score = 0.0
            for src in sources:
                score, _, _ = _best_matching_snippet(claim_tokens, src.text)
                if score > best_score:
                    best_score = score
                    best_idx = src.index
            if best_idx is not None and best_score >= min_score:
                if sentence.endswith((".", "!", "?")):
                    annotated.append(f"{sentence[:-1]} [{best_idx}]{sentence[-1]}")
                else:
                    annotated.append(f"{sentence} [{best_idx}]")
            else:
                annotated.append(sentence)
        return " ".join(annotated)


def format_bibliography(sources: Sequence[SourcePassage], used_indices: Sequence[int]) -> list[str]:
    """Build deterministic formatted bibliography lines for cited indices."""
    by_idx = {src.index: src for src in sources}
    lines: list[str] = []
    for idx in sorted(set(used_indices)):
        src = by_idx.get(idx)
        if src is None:
            continue
        label = src.title or src.document_id or src.chunk_id
        lines.append(f"[{idx}] {label} ({src.chunk_id})")
    return lines
