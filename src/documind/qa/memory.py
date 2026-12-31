"""Conversation memory, compaction, and follow-up query rewriting."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal, Sequence

from documind.qa.prompts import estimate_tokens

Role = Literal["user", "assistant", "system"]

_PRONOUN_RE = re.compile(r"\b(?:it|its|they|them|their|that|this|those|these)\b", re.IGNORECASE)
_ELLIPTICAL_RE = re.compile(
    r"^(?:what about|how about|and\b|also\b|why\??|when\??|where\??|can you explain|tell me more)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
        "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "them", "these", "they", "this", "those", "to",
        "was", "were", "what", "when", "where", "which", "who", "why", "with",
        "about", "more", "tell", "explain", "please", "also", "can", "you",
    }
)


@dataclass(frozen=True)
class Turn:
    """Single message recorded inside a conversation session."""

    role: Role
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        """Estimated tokens consumed by this turn."""
        return estimate_tokens(self.content) + 4


@dataclass(frozen=True)
class MemorySnapshot:
    """Compacted representation of a conversation ready for prompt injection."""

    summary: str
    recent_turns: tuple[Turn, ...]
    total_tokens: int
    dropped_turn_count: int

    def format_history(self) -> str:
        """Render the compacted summary and recent turns as plain transcript text."""
        parts: list[str] = []
        if self.summary:
            parts.append(f"Earlier summary: {self.summary}")
        for turn in self.recent_turns:
            parts.append(f"{turn.role.capitalize()}: {turn.content}")
        return "\n".join(parts)


class ConversationMemory:
    """Maintain session history with automatic token-budgeted compaction."""

    def __init__(
        self,
        *,
        max_turns: int = 20,
        max_tokens: int = 1200,
        summary_max_chars: int = 400,
    ) -> None:
        if max_turns <= 0 or max_tokens <= 0:
            raise ValueError("max_turns and max_tokens must be positive")
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.summary_max_chars = summary_max_chars
        self._turns: list[Turn] = []
        self._summary: str = ""
        self._dropped_count: int = 0

    def add(self, role: Role, content: str, metadata: dict[str, str] | None = None) -> Turn:
        """Append a turn and compact older messages if limits are exceeded."""
        turn = Turn(role=role, content=content.strip(), metadata=dict(metadata or {}))
        self._turns.append(turn)
        self._compact()
        return turn

    @property
    def turns(self) -> tuple[Turn, ...]:
        """Current uncompacted recent turns."""
        return tuple(self._turns)

    @property
    def summary(self) -> str:
        """Rolling extractive summary of evicted older turns."""
        return self._summary

    def clear(self) -> None:
        """Reset all stored turns and summaries."""
        self._turns.clear()
        self._summary = ""
        self._dropped_count = 0

    def _current_tokens(self) -> int:
        return sum(turn.token_count for turn in self._turns) + estimate_tokens(self._summary)

    def _fold_into_summary(self, turn: Turn) -> None:
        snippet = " ".join(turn.content.split())
        if len(snippet) > 90:
            snippet = snippet[:87].rstrip() + "..."
        fragment = f"{turn.role}: {snippet}"
        combined = f"{self._summary}; {fragment}" if self._summary else fragment
        if len(combined) > self.summary_max_chars:
            combined = "..." + combined[-(self.summary_max_chars - 3) :]
        self._summary = combined
        self._dropped_count += 1

    def _compact(self) -> None:
        while len(self._turns) > self.max_turns or (
            len(self._turns) > 2 and self._current_tokens() > self.max_tokens
        ):
            evicted = self._turns.pop(0)
            self._fold_into_summary(evicted)

    def snapshot(self) -> MemorySnapshot:
        """Return an immutable snapshot of the current compacted state."""
        return MemorySnapshot(
            summary=self._summary,
            recent_turns=tuple(self._turns),
            total_tokens=self._current_tokens(),
            dropped_turn_count=self._dropped_count,
        )


def _extract_focus_terms(turns: Sequence[Turn], *, limit: int = 5) -> list[str]:
    """Pull salient topic terms from the most recent user/assistant turns."""
    candidates: list[str] = []
    seen: set[str] = set()
    for turn in reversed(turns[-4:]):
        for word in _WORD_RE.findall(turn.content):
            low = word.lower()
            if len(low) <= 2 or low in _STOPWORDS or low in seen:
                continue
            seen.add(low)
            candidates.append(word)
            if len(candidates) >= limit:
                return candidates
    return candidates


def needs_rewrite(query: str) -> bool:
    """Return True when a user query likely depends on prior conversation turns."""
    stripped = query.strip()
    if not stripped:
        return False
    if _ELLIPTICAL_RE.search(stripped):
        return True
    if _PRONOUN_RE.search(stripped) and len(stripped.split()) <= 14:
        return True
    return len(stripped.split()) <= 3


@dataclass(frozen=True)
class RewriteResult:
    """Outcome of rewriting a follow-up question into a standalone query."""

    original: str
    rewritten: str
    was_rewritten: bool
    context_terms: tuple[str, ...]


class FollowUpRewriter:
    """Deterministically rewrite conversational follow-ups for retrieval."""

    def __init__(self, *, max_context_terms: int = 5) -> None:
        self.max_context_terms = max_context_terms

    def rewrite(self, query: str, history: Sequence[Turn] | ConversationMemory) -> RewriteResult:
        """Produce a standalone query enriched with prior topic terms when needed."""
        turns = history.turns if isinstance(history, ConversationMemory) else tuple(history)
        cleaned = " ".join(query.strip().split())
        if not turns or not cleaned or not needs_rewrite(cleaned):
            return RewriteResult(cleaned, cleaned, False, ())

        prior_user = [turn for turn in turns if turn.role == "user"]
        anchor_turns = prior_user[-2:] + [turn for turn in turns if turn.role == "assistant"][-1:]
        focus_terms = _extract_focus_terms(anchor_turns, limit=self.max_context_terms)
        query_lower = {w.lower() for w in _WORD_RE.findall(cleaned)}
        missing_terms = [term for term in focus_terms if term.lower() not in query_lower]

        if not missing_terms:
            return RewriteResult(cleaned, cleaned, False, ())

        suffix = " ".join(missing_terms)
        base = cleaned.rstrip("?")
        rewritten = f"{base} (context: {suffix})"
        if cleaned.endswith("?"):
            rewritten += "?"
        return RewriteResult(cleaned, rewritten, True, tuple(missing_terms))
