"""OCR quality gate and composite confidence scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re


class QualityVerdict(str, Enum):
    """Gate decision produced by `OCRQualityGate`."""

    PASS = "pass"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(slots=True)
class QualityIssue:
    """Actionable diagnostic describing an OCR quality deficiency."""

    code: str
    severity: str
    message: str
    value: float


@dataclass(slots=True)
class QualityReport:
    """Detailed OCR quality evaluation for a page or document."""

    score: float
    verdict: QualityVerdict
    metrics: dict[str, float] = field(default_factory=dict)
    issues: list[QualityIssue] = field(default_factory=list)


class OCRQualityGate:
    """Score extracted OCR text and decide whether to pass, review, or reject."""

    _WORD_RE = re.compile(r"[A-Za-z]+")
    _VOWELS = frozenset("aeiouyAEIOUY")
    _GARBAGE_CHARS = frozenset("□■◆◇¤~`|\\^")
    _REPEAT_RE = re.compile(r"(.)\1{4,}")

    def __init__(
        self,
        *,
        pass_threshold: float = 0.78,
        review_threshold: float = 0.50,
        min_chars: int = 20,
        min_word_confidence: float = 0.65,
    ) -> None:
        self.pass_threshold = pass_threshold
        self.review_threshold = review_threshold
        self.min_chars = min_chars
        self.min_word_confidence = min_word_confidence

    def evaluate(
        self,
        text: str,
        *,
        word_confidences: list[float] | None = None,
    ) -> QualityReport:
        """Compute composite OCR quality score and routing verdict."""
        issues: list[QualityIssue] = []
        stripped = text.strip()
        if len(stripped) < self.min_chars:
            issues.append(
                QualityIssue(
                    code="too_short",
                    severity="high",
                    message=f"Extracted text has only {len(stripped)} chars (< {self.min_chars}).",
                    value=float(len(stripped)),
                )
            )
            return QualityReport(
                score=0.0 if not stripped else 0.25,
                verdict=QualityVerdict.REJECT,
                metrics={"char_count": float(len(stripped))},
                issues=issues,
            )

        non_ws = [ch for ch in stripped if not ch.isspace()]
        total_non_ws = max(len(non_ws), 1)
        alnum_ratio = sum(1 for ch in non_ws if ch.isalnum()) / total_non_ws
        garbage_ratio = sum(1 for ch in non_ws if ch in self._GARBAGE_CHARS or not ch.isprintable()) / total_non_ws

        words = self._WORD_RE.findall(stripped)
        vowel_plausibility = self._vowel_plausibility(words)
        repeat_penalty = min(1.0, len(self._REPEAT_RE.findall(stripped)) * 0.2)

        if word_confidences:
            clamped = [max(0.0, min(1.0, c)) for c in word_confidences]
            mean_conf = sum(clamped) / len(clamped)
            low_conf_ratio = sum(1 for c in clamped if c < self.min_word_confidence) / len(clamped)
        else:
            mean_conf = alnum_ratio * 0.5 + vowel_plausibility * 0.5
            low_conf_ratio = 0.0

        metrics = {
            "char_count": float(len(stripped)),
            "word_count": float(len(words)),
            "alnum_ratio": round(alnum_ratio, 4),
            "garbage_ratio": round(garbage_ratio, 4),
            "vowel_plausibility": round(vowel_plausibility, 4),
            "mean_confidence": round(mean_conf, 4),
            "low_confidence_ratio": round(low_conf_ratio, 4),
            "repeat_penalty": round(repeat_penalty, 4),
        }

        if garbage_ratio > 0.03:
            issues.append(
                QualityIssue(
                    code="high_garbage_ratio",
                    severity="high",
                    message="Replacement or unprintable glyph ratio exceeds 3%.",
                    value=metrics["garbage_ratio"],
                )
            )
        if alnum_ratio < 0.55:
            issues.append(
                QualityIssue(
                    code="low_alnum_ratio",
                    severity="medium",
                    message="Alphanumeric ratio is below 0.55; page may contain scan noise.",
                    value=metrics["alnum_ratio"],
                )
            )
        if words and vowel_plausibility < 0.65:
            issues.append(
                QualityIssue(
                    code="low_lexical_plausibility",
                    severity="medium",
                    message="Many alphabetic tokens lack normal vowel patterns.",
                    value=metrics["vowel_plausibility"],
                )
            )
        if word_confidences and mean_conf < self.min_word_confidence:
            issues.append(
                QualityIssue(
                    code="low_ocr_confidence",
                    severity="high",
                    message="Mean OCR word confidence is below threshold.",
                    value=metrics["mean_confidence"],
                )
            )
        if repeat_penalty > 0.0:
            issues.append(
                QualityIssue(
                    code="character_repetition",
                    severity="low",
                    message="Detected long repeated character sequences typical of OCR artifacts.",
                    value=metrics["repeat_penalty"],
                )
            )

        score = (
            0.40 * mean_conf
            + 0.25 * min(1.0, alnum_ratio / 0.8)
            + 0.25 * vowel_plausibility
            + 0.10 * max(0.0, 1.0 - garbage_ratio * 10.0)
        )
        score = max(0.0, min(1.0, score - repeat_penalty * 0.25))
        score = round(score, 4)

        if score >= self.pass_threshold and not any(i.severity == "high" for i in issues):
            verdict = QualityVerdict.PASS
        elif score >= self.review_threshold:
            verdict = QualityVerdict.REVIEW
        else:
            verdict = QualityVerdict.REJECT

        return QualityReport(score=score, verdict=verdict, metrics=metrics, issues=issues)

    def evaluate_pages(
        self,
        pages: list[tuple[str, list[float] | None]],
    ) -> list[QualityReport]:
        """Evaluate a sequence of `(page_text, word_confidences)` tuples."""
        return [self.evaluate(text, word_confidences=confs) for text, confs in pages]

    def _vowel_plausibility(self, words: list[str]) -> float:
        long_words = [w for w in words if len(w) >= 3]
        if not long_words:
            return 1.0 if words else 0.0
        plausible = 0
        for word in long_words:
            if word.isupper() and len(word) <= 5:
                plausible += 1
                continue
            vowel_count = sum(1 for ch in word if ch in self._VOWELS)
            ratio = vowel_count / len(word)
            if 0.12 <= ratio <= 0.85:
                plausible += 1
        return plausible / len(long_words)
