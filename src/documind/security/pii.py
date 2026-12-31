"""PII entity detection with Luhn credit-card and IBAN mod-97 validation."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Iterable, Literal

PIIType = Literal["email", "phone", "ssn", "credit_card", "iban", "ipv4"]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)(\d{3})-(?!00)(\d{2})-(?!0000)(\d{4})\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?<!\d)")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

_TYPE_PRIORITY: dict[PIIType, int] = {
    "credit_card": 6,
    "iban": 5,
    "ssn": 4,
    "email": 3,
    "phone": 2,
    "ipv4": 1,
}


@dataclass(frozen=True)
class PIIFinding:
    """Detected PII span within source text."""

    kind: PIIType
    value: str
    start: int
    end: int
    confidence: float
    validated: bool = True


def luhn_check(candidate: str) -> bool:
    """Return True if ``candidate`` digits satisfy the Luhn checksum algorithm."""
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


def iban_check(candidate: str) -> bool:
    """Return True if ``candidate`` passes ISO 13616 IBAN mod-97 validation."""
    compact = "".join(ch for ch in candidate.upper() if ch.isalnum())
    if not 15 <= len(compact) <= 34:
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit()):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric_parts: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        else:
            numeric_parts.append(str(ord(ch) - ord("A") + 10))
    remainder = 0
    for chunk in "".join(numeric_parts):
        remainder = (remainder * 10 + int(chunk)) % 97
    return remainder == 1


def _valid_ipv4(candidate: str) -> bool:
    try:
        ipaddress.IPv4Address(candidate)
        return True
    except ipaddress.AddressValueError:
        return False


def _resolve_overlaps(findings: list[PIIFinding]) -> list[PIIFinding]:
    """Keep non-overlapping findings favoring higher priority and longer spans."""
    ranked = sorted(
        findings,
        key=lambda f: (_TYPE_PRIORITY[f.kind], f.end - f.start, -f.start),
        reverse=True,
    )
    accepted: list[PIIFinding] = []
    for item in ranked:
        if any(not (item.end <= other.start or item.start >= other.end) for other in accepted):
            continue
        accepted.append(item)
    return sorted(accepted, key=lambda f: (f.start, f.end))


class PIIDetector:
    """Scan text for sensitive PII entities with structural checksum verification."""

    def __init__(self, *, enabled_types: Iterable[PIIType] | None = None) -> None:
        all_types: set[PIIType] = {"email", "phone", "ssn", "credit_card", "iban", "ipv4"}
        self.enabled_types: frozenset[PIIType] = (
            frozenset(enabled_types) if enabled_types is not None else frozenset(all_types)
        )

    def detect(self, text: str) -> list[PIIFinding]:
        """Return sorted non-overlapping PII findings detected in ``text``."""
        if not text:
            return []
        findings: list[PIIFinding] = []

        if "email" in self.enabled_types:
            for m in _EMAIL_RE.finditer(text):
                findings.append(PIIFinding("email", m.group(0), m.start(), m.end(), 0.98, True))

        if "ssn" in self.enabled_types:
            for m in _SSN_RE.finditer(text):
                findings.append(PIIFinding("ssn", m.group(0), m.start(), m.end(), 0.95, True))

        if "credit_card" in self.enabled_types:
            for m in _CARD_RE.finditer(text):
                raw = m.group(0).strip(" -")
                if not raw:
                    continue
                if luhn_check(raw):
                    start = m.start() + m.group(0).find(raw)
                    findings.append(
                        PIIFinding("credit_card", raw, start, start + len(raw), 0.99, True)
                    )

        if "iban" in self.enabled_types:
            for m in _IBAN_RE.finditer(text):
                raw = m.group(0)
                if iban_check(raw):
                    findings.append(PIIFinding("iban", raw, m.start(), m.end(), 0.99, True))

        if "phone" in self.enabled_types:
            for m in _PHONE_RE.finditer(text):
                digits = sum(1 for ch in m.group(0) if ch.isdigit())
                if 10 <= digits <= 15:
                    findings.append(PIIFinding("phone", m.group(0), m.start(), m.end(), 0.88, True))

        if "ipv4" in self.enabled_types:
            for m in _IPV4_RE.finditer(text):
                if _valid_ipv4(m.group(0)):
                    findings.append(PIIFinding("ipv4", m.group(0), m.start(), m.end(), 0.90, True))

        return _resolve_overlaps(findings)

    def summarize(self, text: str) -> dict[str, int]:
        """Return counts of detected PII findings grouped by entity kind."""
        counts: dict[str, int] = {}
        for item in self.detect(text):
            counts[item.kind] = counts.get(item.kind, 0) + 1
        return counts

    def contains_pii(self, text: str) -> bool:
        """Return True if at least one enabled PII entity is detected."""
        return bool(self.detect(text))
