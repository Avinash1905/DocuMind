"""Document comparison, structural diffing, and diff-focused Q&A."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Literal, Sequence

from documind.qa.citations import split_sentences

ChangeKind = Literal["unchanged", "added", "removed", "modified"]
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(frozen=True)
class DiffSegment:
    """Aligned sentence-level difference between two document versions."""

    kind: ChangeKind
    left_text: str
    right_text: str
    left_index: int | None
    right_index: int | None
    similarity: float


@dataclass(frozen=True)
class DocumentDiff:
    """Complete comparison output between a baseline and updated document."""

    left_label: str
    right_label: str
    segments: tuple[DiffSegment, ...]
    overall_similarity: float
    added_count: int
    removed_count: int
    modified_count: int
    unchanged_count: int

    def changed_segments(self) -> tuple[DiffSegment, ...]:
        """Return only segments that were added, removed, or modified."""
        return tuple(seg for seg in self.segments if seg.kind != "unchanged")

    def summary_line(self) -> str:
        """Compact one-line human-readable summary of diff counts."""
        return (
            f"{self.left_label} -> {self.right_label}: "
            f"similarity={self.overall_similarity:.2%}, "
            f"added={self.added_count}, removed={self.removed_count}, "
            f"modified={self.modified_count}, unchanged={self.unchanged_count}"
        )


def _normalize_sentence(text: str) -> str:
    return " ".join(text.lower().split())


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) > 2}


def _segment_pair(
    left_sents: Sequence[str],
    right_sents: Sequence[str],
    i1: int,
    i2: int,
    j1: int,
    j2: int,
) -> list[DiffSegment]:
    segments: list[DiffSegment] = []
    paired = min(i2 - i1, j2 - j1)
    for offset in range(paired):
        l_text = left_sents[i1 + offset]
        r_text = right_sents[j1 + offset]
        ratio = difflib.SequenceMatcher(
            None, _normalize_sentence(l_text), _normalize_sentence(r_text)
        ).ratio()
        segments.append(
            DiffSegment("modified", l_text, r_text, i1 + offset, j1 + offset, round(ratio, 4))
        )
    for idx in range(i1 + paired, i2):
        segments.append(DiffSegment("removed", left_sents[idx], "", idx, None, 0.0))
    for idx in range(j1 + paired, j2):
        segments.append(DiffSegment("added", "", right_sents[idx], None, idx, 0.0))
    return segments


def compare_documents(
    left_text: str,
    right_text: str,
    *,
    left_label: str = "Document A",
    right_label: str = "Document B",
) -> DocumentDiff:
    """Compare two documents at sentence granularity with alignment metadata."""
    left_sents = split_sentences(left_text)
    right_sents = split_sentences(right_text)
    left_norm = [_normalize_sentence(s) for s in left_sents]
    right_norm = [_normalize_sentence(s) for s in right_sents]

    matcher = difflib.SequenceMatcher(None, left_norm, right_norm)
    segments: list[DiffSegment] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                segments.append(
                    DiffSegment(
                        "unchanged",
                        left_sents[i1 + offset],
                        right_sents[j1 + offset],
                        i1 + offset,
                        j1 + offset,
                        1.0,
                    )
                )
        elif tag == "delete":
            for idx in range(i1, i2):
                segments.append(DiffSegment("removed", left_sents[idx], "", idx, None, 0.0))
        elif tag == "insert":
            for idx in range(j1, j2):
                segments.append(DiffSegment("added", "", right_sents[idx], None, idx, 0.0))
        else:
            segments.extend(_segment_pair(left_sents, right_sents, i1, i2, j1, j2))

    char_sim = difflib.SequenceMatcher(
        None, _normalize_sentence(left_text), _normalize_sentence(right_text)
    ).ratio()
    return DocumentDiff(
        left_label=left_label,
        right_label=right_label,
        segments=tuple(segments),
        overall_similarity=round(char_sim, 4),
        added_count=sum(1 for s in segments if s.kind == "added"),
        removed_count=sum(1 for s in segments if s.kind == "removed"),
        modified_count=sum(1 for s in segments if s.kind == "modified"),
        unchanged_count=sum(1 for s in segments if s.kind == "unchanged"),
    )


@dataclass(frozen=True)
class DiffAnswer:
    """Answer payload for a question asked over the differences of two documents."""

    question: str
    summary: str
    relevant_segments: tuple[DiffSegment, ...]
    diff_overview: str


def answer_diff_question(
    question: str,
    diff: DocumentDiff,
    *,
    max_segments: int = 5,
) -> DiffAnswer:
    """Answer a question focusing on matching additions, removals, and edits."""
    q_tokens = _tokenize(question)
    changed = diff.changed_segments()
    if not changed:
        return DiffAnswer(
            question=question,
            summary=f"No differences were found between {diff.left_label} and {diff.right_label}.",
            relevant_segments=(),
            diff_overview=diff.summary_line(),
        )

    scored: list[tuple[float, int, DiffSegment]] = []
    for order, seg in enumerate(changed):
        seg_tokens = _tokenize(f"{seg.left_text} {seg.right_text}")
        overlap = len(q_tokens & seg_tokens)
        score = overlap / max(1, len(q_tokens)) if q_tokens else 1.0
        scored.append((score, -order, seg))
    scored.sort(reverse=True)

    matching = [seg for score, _, seg in scored if score > 0][:max_segments]
    if not matching:
        matching = list(changed[:max_segments])

    lines: list[str] = []
    for seg in matching:
        if seg.kind == "added":
            lines.append(f"- Added in {diff.right_label}: {seg.right_text}")
        elif seg.kind == "removed":
            lines.append(f"- Removed from {diff.left_label}: {seg.left_text}")
        else:
            lines.append(
                f"- Modified ({diff.left_label} -> {diff.right_label}): "
                f"'{seg.left_text}' => '{seg.right_text}'"
            )

    summary = f"Found {len(matching)} relevant change(s):\n" + "\n".join(lines)
    return DiffAnswer(
        question=question,
        summary=summary,
        relevant_segments=tuple(matching),
        diff_overview=diff.summary_line(),
    )


def inline_word_diff(left_text: str, right_text: str) -> str:
    """Render a compact inline word-level diff using ``[-...-]`` and ``{+...+}``."""
    left_words = left_text.split()
    right_words = right_text.split()
    matcher = difflib.SequenceMatcher(None, left_words, right_words)
    tokens: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            tokens.extend(left_words[i1:i2])
        elif tag == "delete":
            tokens.append("[-" + " ".join(left_words[i1:i2]) + "-]")
        elif tag == "insert":
            tokens.append("{+" + " ".join(right_words[j1:j2]) + "+}")
        else:
            tokens.append("[-" + " ".join(left_words[i1:i2]) + "-]")
            tokens.append("{+" + " ".join(right_words[j1:j2]) + "+}")
    return " ".join(tokens)
