"""Answer guardrails, numeric grounding, and hallucination checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

from documind.qa.citations import split_sentences, strip_citations

Severity = Literal["info", "warn", "block"]

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_ABSTENTION_PATTERNS = (
    re.compile(r"\binsufficient evidence\b", re.IGNORECASE),
    re.compile(r"\bdo not have enough information\b", re.IGNORECASE),
    re.compile(r"\bcannot be determined\b", re.IGNORECASE),
    re.compile(r"\bnot mentioned in the (?:context|evidence|documents?)\b", re.IGNORECASE),
    re.compile(r"\bno (?:directly )?matching evidence\b", re.IGNORECASE),
)
_HEDGE_WORDS = frozenset(
    {"maybe", "perhaps", "possibly", "probably", "might", "could", "appears", "seems", "likely"}
)
_COMMON_WORDS = frozenset(
    {
        "that", "this", "with", "from", "have", "been", "were", "will", "would",
        "could", "should", "about", "there", "their", "which", "these", "those",
        "when", "where", "what", "while", "into", "over", "under", "more", "most",
        "some", "such", "only", "also", "very", "than", "then", "because", "through",
    }
)


@dataclass(frozen=True)
class GuardrailViolation:
    """Single rule finding raised during guardrail evaluation."""

    rule: str
    severity: Severity
    message: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class GuardrailResult:
    """Aggregate verdict returned after evaluating all guardrails."""

    action: Literal["allow", "warn", "block"]
    is_abstention: bool
    hallucination_risk: float
    violations: tuple[GuardrailViolation, ...]
    sanitized_answer: str


def _normalize_number(token: str) -> str:
    return token.replace(",", "").rstrip(".")


def _content_words(text: str) -> set[str]:
    return {
        word.lower()
        for word in _WORD_RE.findall(text)
        if word.lower() not in _COMMON_WORDS
    }


def detect_abstention(answer: str) -> bool:
    """Return True when the answer explicitly declines to answer due to missing data."""
    return any(pattern.search(answer) for pattern in _ABSTENTION_PATTERNS)


def find_ungrounded_numbers(answer: str, context_texts: Sequence[str]) -> list[str]:
    """Identify numeric literals in ``answer`` absent from the combined context."""
    context_numbers = {
        _normalize_number(m.group(0))
        for text in context_texts
        for m in _NUMBER_RE.finditer(text)
    }
    ungrounded: list[str] = []
    seen: set[str] = set()
    for match in _NUMBER_RE.finditer(strip_citations(answer)):
        raw = match.group(0)
        norm = _normalize_number(raw)
        if norm not in context_numbers and norm not in seen:
            seen.add(norm)
            ungrounded.append(raw)
    return ungrounded


def unsupported_sentence_ratio(
    answer: str,
    context_texts: Sequence[str],
    *,
    min_overlap: float = 0.35,
) -> tuple[float, list[str]]:
    """Measure the share of answer sentences lacking lexical support in context."""
    context_vocab: set[str] = set()
    for text in context_texts:
        context_vocab.update(_content_words(text))

    sentences = split_sentences(strip_citations(answer))
    if not sentences:
        return 0.0, []

    unsupported: list[str] = []
    for sentence in sentences:
        if detect_abstention(sentence):
            continue
        words = _content_words(sentence)
        if len(words) < 3:
            continue
        overlap = len(words & context_vocab) / len(words)
        if overlap < min_overlap:
            unsupported.append(sentence)

    return round(len(unsupported) / len(sentences), 4), unsupported


class AnswerGuardrails:
    """Evaluate generated answers for hallucination risk and policy violations."""

    def __init__(
        self,
        *,
        max_hallucination_risk: float = 0.5,
        max_answer_chars: int = 4000,
        block_ungrounded_numbers: bool = False,
        blocked_patterns: Sequence[str] = (),
        fallback_message: str = (
            "The answer could not be verified against the available documents."
        ),
    ) -> None:
        self.max_hallucination_risk = max_hallucination_risk
        self.max_answer_chars = max_answer_chars
        self.block_ungrounded_numbers = block_ungrounded_numbers
        self.blocked_patterns = tuple(re.compile(pat, re.IGNORECASE) for pat in blocked_patterns)
        self.fallback_message = fallback_message

    def evaluate(
        self,
        answer: str,
        context_texts: Sequence[str],
    ) -> GuardrailResult:
        """Run all configured checks and return a composite guardrail decision."""
        violations: list[GuardrailViolation] = []
        abstention = detect_abstention(answer)

        if not answer.strip():
            violations.append(
                GuardrailViolation("empty_answer", "block", "Generated answer is empty.")
            )
            return GuardrailResult("block", True, 0.0, tuple(violations), self.fallback_message)

        if len(answer) > self.max_answer_chars:
            violations.append(
                GuardrailViolation(
                    "max_length",
                    "warn",
                    f"Answer length {len(answer)} exceeds limit {self.max_answer_chars}.",
                )
            )

        for pattern in self.blocked_patterns:
            match = pattern.search(answer)
            if match:
                violations.append(
                    GuardrailViolation(
                        "blocked_pattern",
                        "block",
                        f"Answer matched restricted pattern '{pattern.pattern}'.",
                        (match.group(0),),
                    )
                )

        ungrounded_nums = [] if abstention else find_ungrounded_numbers(answer, context_texts)
        if ungrounded_nums:
            severity: Severity = "block" if self.block_ungrounded_numbers else "warn"
            violations.append(
                GuardrailViolation(
                    "ungrounded_numbers",
                    severity,
                    "Answer contains numbers not found in the retrieved context.",
                    tuple(ungrounded_nums),
                )
            )

        unsup_ratio, unsup_sentences = (
            (0.0, []) if abstention else unsupported_sentence_ratio(answer, context_texts)
        )
        words = [w.lower() for w in _WORD_RE.findall(strip_citations(answer))]
        hedge_ratio = sum(1 for w in words if w in _HEDGE_WORDS) / max(1, len(words))

        risk = unsup_ratio * 0.7 + min(0.25, len(ungrounded_nums) * 0.1) + min(0.15, hedge_ratio)
        risk = round(min(1.0, risk), 4)

        if unsup_sentences:
            violations.append(
                GuardrailViolation(
                    "unsupported_claims",
                    "block" if risk >= self.max_hallucination_risk else "warn",
                    f"{len(unsup_sentences)} sentence(s) lack lexical support in context.",
                    tuple(unsup_sentences[:3]),
                )
            )

        if any(v.severity == "block" for v in violations):
            action: Literal["allow", "warn", "block"] = "block"
            sanitized = self.fallback_message
        elif violations:
            action = "warn"
            sanitized = answer[: self.max_answer_chars]
        else:
            action = "allow"
            sanitized = answer

        return GuardrailResult(
            action=action,
            is_abstention=abstention,
            hallucination_risk=risk,
            violations=tuple(violations),
            sanitized_answer=sanitized,
        )
