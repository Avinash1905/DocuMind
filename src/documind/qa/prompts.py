"""Versioned prompt registry and token-budget context packer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")

TruncationStrategy = Literal["head", "tail", "middle", "drop"]


class PromptError(ValueError):
    """Raised when prompt lookup, registration, or rendering fails."""


def estimate_tokens(text: str, *, chars_per_token: float = 4.0) -> int:
    """Estimate token count using both character length and punctuation splits.

    Takes the conservative maximum of a character-ratio estimate and a
    word/punctuation estimate so packed prompts stay safely within limits.
    """
    if not text:
        return 0
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive")
    by_chars = math.ceil(len(text) / chars_per_token)
    by_units = len(_TOKEN_RE.findall(text))
    return max(by_chars, by_units)


@dataclass(frozen=True)
class PromptTemplate:
    """Immutable, versioned prompt template with system and user sections."""

    name: str
    version: str
    system: str
    user: str
    description: str = ""
    defaults: dict[str, str] = field(default_factory=dict)

    def placeholders(self) -> frozenset[str]:
        """Return all named placeholders referenced in system or user text."""
        names = set(_PLACEHOLDER_RE.findall(self.system))
        names.update(_PLACEHOLDER_RE.findall(self.user))
        return frozenset(names)

    def render(self, variables: Mapping[str, object]) -> tuple[str, str]:
        """Render system and user strings with strict placeholder validation."""
        merged: dict[str, str] = dict(self.defaults)
        for key, value in variables.items():
            merged[key] = "" if value is None else str(value)

        missing = sorted(self.placeholders() - merged.keys())
        if missing:
            raise PromptError(
                f"Template '{self.name}@{self.version}' missing variables: {', '.join(missing)}"
            )

        def _substitute(match: re.Match[str]) -> str:
            return merged[match.group(1)]

        return (
            _PLACEHOLDER_RE.sub(_substitute, self.system),
            _PLACEHOLDER_RE.sub(_substitute, self.user),
        )


class PromptRegistry:
    """In-memory registry storing versioned prompt templates."""

    def __init__(self) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._latest: dict[str, str] = {}

    def register(self, template: PromptTemplate, *, set_default: bool = True) -> None:
        """Register a prompt template under its name and version."""
        if not template.name or not template.version:
            raise PromptError("Template name and version must be non-empty")
        versions = self._templates.setdefault(template.name, {})
        if template.version in versions:
            raise PromptError(f"Template '{template.name}@{template.version}' already registered")
        versions[template.version] = template
        if set_default or template.name not in self._latest:
            self._latest[template.name] = template.version

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a template by name and optional explicit version."""
        versions = self._templates.get(name)
        if not versions:
            raise PromptError(f"Unknown prompt template: '{name}'")
        resolved = version or self._latest[name]
        template = versions.get(resolved)
        if template is None:
            raise PromptError(f"Unknown version '{resolved}' for template '{name}'")
        return template

    def list_templates(self) -> list[tuple[str, list[str], str]]:
        """Return sorted tuples of (name, available_versions, default_version)."""
        result: list[tuple[str, list[str], str]] = []
        for name in sorted(self._templates):
            result.append((name, sorted(self._templates[name]), self._latest[name]))
        return result


@dataclass(frozen=True)
class ContextChunk:
    """A candidate evidence snippet for inclusion in a prompt."""

    chunk_id: str
    text: str
    score: float = 0.0
    source: str = ""
    pinned: bool = False


@dataclass(frozen=True)
class PackedChunk:
    """A chunk accepted into the packed context with token accounting."""

    chunk_id: str
    source: str
    text: str
    tokens: int
    truncated: bool


@dataclass(frozen=True)
class PackedContext:
    """Result of packing candidate context chunks within a token budget."""

    items: tuple[PackedChunk, ...]
    total_tokens: int
    budget_tokens: int
    dropped_ids: tuple[str, ...]

    def format_blocks(self, *, separator: str = "\n\n") -> str:
        """Format packed chunks as numbered evidence blocks."""
        blocks = [
            f"[{idx}] ({item.chunk_id}{' | ' + item.source if item.source else ''})\n{item.text}"
            for idx, item in enumerate(self.items, start=1)
        ]
        return separator.join(blocks)


def _truncate_text(
    text: str,
    max_tokens: int,
    strategy: TruncationStrategy,
    chars_per_token: float,
) -> str:
    """Truncate text to roughly fit within ``max_tokens``."""
    if max_tokens <= 0 or strategy == "drop":
        return ""
    char_limit = max(1, int(max_tokens * chars_per_token))
    if estimate_tokens(text, chars_per_token=chars_per_token) <= max_tokens:
        return text

    marker = " ... "
    if strategy == "head":
        clipped = text[: max(1, char_limit - len(marker))].rstrip() + marker.rstrip()
    elif strategy == "tail":
        clipped = marker.lstrip() + text[-max(1, char_limit - len(marker)) :].lstrip()
    else:
        available = max(2, char_limit - len(marker))
        half = available // 2
        clipped = text[:half].rstrip() + marker + text[-half:].lstrip()

    while clipped and estimate_tokens(clipped, chars_per_token=chars_per_token) > max_tokens:
        shrink = max(1, len(clipped) // 10)
        if len(clipped) <= shrink:
            return ""
        clipped = clipped[:-shrink].rstrip()
    return clipped


class TokenBudgetPacker:
    """Pack ranked context chunks into a prompt while respecting a token budget."""

    def __init__(
        self,
        max_tokens: int,
        *,
        reserve_tokens: int = 256,
        overhead_per_chunk: int = 12,
        chars_per_token: float = 4.0,
        truncation: TruncationStrategy = "middle",
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0 or reserve_tokens >= max_tokens:
            raise ValueError("reserve_tokens must be in [0, max_tokens)")
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens
        self.overhead_per_chunk = overhead_per_chunk
        self.chars_per_token = chars_per_token
        self.truncation = truncation

    @property
    def available_tokens(self) -> int:
        """Maximum tokens available for context chunks after reservation."""
        return self.max_tokens - self.reserve_tokens

    def pack(
        self,
        chunks: Sequence[ContextChunk],
        *,
        fixed_prompt_tokens: int = 0,
    ) -> PackedContext:
        """Select and optionally truncate chunks ordered by pin flag then score."""
        budget = max(0, self.available_tokens - max(0, fixed_prompt_tokens))
        ordered = sorted(
            chunks,
            key=lambda c: (1 if c.pinned else 0, c.score, c.chunk_id),
            reverse=True,
        )
        accepted: list[PackedChunk] = []
        dropped: list[str] = []
        used = 0

        for chunk in ordered:
            remaining = budget - used - self.overhead_per_chunk
            if remaining <= 0:
                dropped.append(chunk.chunk_id)
                continue
            token_count = estimate_tokens(chunk.text, chars_per_token=self.chars_per_token)
            if token_count <= remaining:
                accepted.append(
                    PackedChunk(chunk.chunk_id, chunk.source, chunk.text, token_count, False)
                )
                used += token_count + self.overhead_per_chunk
                continue
            clipped = _truncate_text(chunk.text, remaining, self.truncation, self.chars_per_token)
            if not clipped:
                dropped.append(chunk.chunk_id)
                continue
            clipped_tokens = estimate_tokens(clipped, chars_per_token=self.chars_per_token)
            accepted.append(
                PackedChunk(chunk.chunk_id, chunk.source, clipped, clipped_tokens, True)
            )
            used += clipped_tokens + self.overhead_per_chunk

        return PackedContext(
            items=tuple(accepted),
            total_tokens=used,
            budget_tokens=budget,
            dropped_ids=tuple(dropped),
        )


def build_default_registry() -> PromptRegistry:
    """Create a prompt registry preloaded with DocuMind QA templates."""
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            name="qa_grounded",
            version="1.0",
            description="Grounded single-turn QA with inline numeric citations.",
            system=(
                "Answer strictly from the provided evidence blocks. "
                "Cite every factual claim with [n]. If insufficient evidence exists, say so."
            ),
            user="Question: {question}\n\nEvidence:\n{context}\n\n{instructions}",
            defaults={"instructions": "Respond concisely in plain prose."},
        )
    )
    registry.register(
        PromptTemplate(
            name="qa_compare",
            version="1.0",
            description="Compare two document versions or sources.",
            system="Identify agreements, contradictions, and missing details across sources.",
            user="Focus: {question}\n\nSource A:\n{left}\n\nSource B:\n{right}",
        )
    )
    return registry
