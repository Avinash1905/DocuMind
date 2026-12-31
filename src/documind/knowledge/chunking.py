"""Recursive, sliding-window, and lexical-semantic document chunkers."""

from __future__ import annotations

import re

from documind.knowledge.base import Chunk, DocumentRecord, tokenize_terms

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _make_chunk(
    doc: DocumentRecord,
    text: str,
    index: int,
    start_char: int,
    strategy: str,
) -> Chunk:
    meta = dict(doc.metadata)
    meta["chunk_strategy"] = strategy
    if doc.title and "title" not in meta:
        meta["title"] = doc.title
    return Chunk(
        chunk_id=f"{doc.doc_id}::chunk_{index:04d}",
        doc_id=doc.doc_id,
        text=text,
        index=index,
        start_char=start_char,
        end_char=start_char + len(text),
        metadata=meta,
    )


class RecursiveChunker:
    """Split text recursively using ordered structural separators with overlap."""

    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def chunk(self, document: DocumentRecord) -> list[Chunk]:
        """Split `document` recursively into size-bounded chunks."""
        text = document.text.strip()
        if not text:
            return []
        raw_parts = self._split_text(text, self.separators)
        merged = self._merge_parts(raw_parts)
        chunks: list[Chunk] = []
        cursor = 0
        for idx, segment in enumerate(merged):
            pos = document.text.find(segment[: min(40, len(segment))], max(0, cursor - self.chunk_overlap))
            start = pos if pos != -1 else cursor
            chunks.append(_make_chunk(document, segment, idx, start, "recursive"))
            cursor = start + len(segment)
        return chunks

    def _split_text(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size or not separators:
            return [text]
        sep = separators[0]
        rest = separators[1:]
        if sep == "":
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        pieces = text.split(sep)
        if len(pieces) == 1:
            return self._split_text(text, rest)
        out: list[str] = []
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            if len(cleaned) > self.chunk_size:
                out.extend(self._split_text(cleaned, rest))
            else:
                out.append(cleaned)
        return out

    def _merge_parts(self, parts: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = f"{current} {part}".strip() if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
                overlap = current[-self.chunk_overlap :].lstrip() if self.chunk_overlap else ""
                if overlap:
                    boundary = overlap.find(" ")
                    if boundary != -1 and boundary < len(overlap) - 1:
                        overlap = overlap[boundary + 1 :]
                current = f"{overlap} {part}".strip() if overlap and len(overlap) + len(part) + 1 <= self.chunk_size else part
            else:
                current = part
        if current:
            chunks.append(current)
        return chunks


class SlidingWindowChunker:
    """Produce overlapping fixed-word-count windows over a document."""

    def __init__(self, *, window_words: int = 120, stride_words: int = 90) -> None:
        if window_words <= 0:
            raise ValueError("window_words must be positive")
        if stride_words <= 0 or stride_words > window_words:
            raise ValueError("stride_words must be in (0, window_words]")
        self.window_words = window_words
        self.stride_words = stride_words

    def chunk(self, document: DocumentRecord) -> list[Chunk]:
        """Slide a word window across `document.text` tracking character spans."""
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", document.text)]
        if not spans:
            return []
        chunks: list[Chunk] = []
        idx = 0
        pos = 0
        while pos < len(spans):
            end_idx = min(pos + self.window_words, len(spans))
            start_char = spans[pos][0]
            end_char = spans[end_idx - 1][1]
            segment = document.text[start_char:end_char]
            chunks.append(_make_chunk(document, segment, idx, start_char, "sliding_window"))
            idx += 1
            if end_idx == len(spans):
                break
            pos += self.stride_words
        return chunks


class SemanticChunker:
    """Group adjacent sentences based on lexical Jaccard topic continuity."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.18,
        max_chars: int = 1000,
        min_chars: int = 120,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.max_chars = max_chars
        self.min_chars = min_chars

    def chunk(self, document: DocumentRecord) -> list[Chunk]:
        """Split document at semantic topic shifts between consecutive sentences."""
        text = document.text.strip()
        if not text:
            return []
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return []

        term_sets = [set(tokenize_terms(s)) for s in sentences]
        groups: list[list[str]] = [[sentences[0]]]
        current_len = len(sentences[0])

        for idx in range(1, len(sentences)):
            sent = sentences[idx]
            sim = self._jaccard(term_sets[idx - 1], term_sets[idx])
            should_split = (
                current_len + len(sent) + 1 > self.max_chars
                or (current_len >= self.min_chars and sim < self.similarity_threshold)
            )
            if should_split:
                groups.append([sent])
                current_len = len(sent)
            else:
                groups[-1].append(sent)
                current_len += len(sent) + 1

        chunks: list[Chunk] = []
        cursor = 0
        for idx, group in enumerate(groups):
            segment = " ".join(group)
            pos = document.text.find(group[0], cursor)
            start = pos if pos != -1 else cursor
            chunks.append(_make_chunk(document, segment, idx, start, "semantic"))
            cursor = start + len(segment)
        return chunks

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)
