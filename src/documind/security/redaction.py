"""Configurable PII redaction, masking, pseudonymization, and token vault."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal, Mapping

from documind.security.pii import PIIDetector, PIIFinding, PIIType

RedactionStrategy = Literal["mask", "placeholder", "hash", "remove", "tokenize"]


@dataclass(frozen=True)
class RedactionEntry:
    """Audit record describing one replaced PII span."""

    kind: PIIType
    start: int
    end: int
    strategy: RedactionStrategy
    replacement: str


@dataclass(frozen=True)
class RedactionResult:
    """Redacted text output paired with replacement metadata."""

    redacted_text: str
    entries: tuple[RedactionEntry, ...]
    counts_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def redaction_count(self) -> int:
        """Total number of spans modified."""
        return len(self.entries)


def mask_value(value: str, kind: PIIType) -> str:
    """Apply format-preserving partial masking appropriate for ``kind``."""
    if kind == "email" and "@" in value:
        local, domain = value.split("@", 1)
        head = local[0] if local else "*"
        return f"{head}***@{domain}"
    if kind == "credit_card":
        digits = [ch for ch in value if ch.isdigit()]
        last4 = "".join(digits[-4:])
        return f"****-****-****-{last4}" if last4 else "****"
    if kind == "ssn":
        return f"***-**-{value[-4:]}" if len(value) >= 4 else "***-**-****"
    if kind == "phone":
        digits = [ch for ch in value if ch.isdigit()]
        last4 = "".join(digits[-4:])
        return f"***-***-{last4}" if last4 else "***-***-****"
    if kind == "iban":
        compact = value.replace(" ", "")
        return f"{compact[:4]}****{compact[-4:]}" if len(compact) >= 8 else "****"
    if kind == "ipv4":
        octets = value.split(".")
        return f"{octets[0]}.{octets[1]}.*.*" if len(octets) == 4 else "*.*.*.*"
    return "*" * len(value)


class TokenVault:
    """In-memory reversible vault mapping surrogate tokens back to originals."""

    def __init__(self, *, prefix: str = "TOK") -> None:
        self._prefix = prefix
        self._forward: dict[tuple[PIIType, str], str] = {}
        self._reverse: dict[str, str] = {}
        self._counter = 0

    def tokenize(self, kind: PIIType, value: str) -> str:
        """Return a stable surrogate token for ``(kind, value)``."""
        key = (kind, value)
        existing = self._forward.get(key)
        if existing is not None:
            return existing
        self._counter += 1
        token = f"<{self._prefix}_{kind.upper()}_{self._counter:04d}>"
        self._forward[key] = token
        self._reverse[token] = value
        return token

    def restore(self, text: str) -> str:
        """Replace known surrogate tokens in ``text`` with original values."""
        restored = text
        for token, original in self._reverse.items():
            restored = restored.replace(token, original)
        return restored

    def size(self) -> int:
        """Number of unique tokenized entities currently retained."""
        return len(self._reverse)


class RedactionEngine:
    """Detect and transform PII spans according to per-type strategies."""

    def __init__(
        self,
        *,
        detector: PIIDetector | None = None,
        default_strategy: RedactionStrategy = "placeholder",
        strategy_overrides: Mapping[PIIType, RedactionStrategy] | None = None,
        hash_salt: str = "",
        vault: TokenVault | None = None,
    ) -> None:
        self.detector = detector or PIIDetector()
        self.default_strategy = default_strategy
        self.strategy_overrides: dict[PIIType, RedactionStrategy] = dict(strategy_overrides or {})
        self.hash_salt = hash_salt
        self.vault = vault or TokenVault()

    def _replace(self, finding: PIIFinding) -> tuple[RedactionStrategy, str]:
        strategy = self.strategy_overrides.get(finding.kind, self.default_strategy)
        if strategy == "mask":
            return strategy, mask_value(finding.value, finding.kind)
        if strategy == "placeholder":
            return strategy, f"[REDACTED_{finding.kind.upper()}]"
        if strategy == "hash":
            digest = hashlib.sha256(
                f"{self.hash_salt}:{finding.kind}:{finding.value}".encode("utf-8")
            ).hexdigest()[:12]
            return strategy, f"[HASH_{finding.kind.upper()}:{digest}]"
        if strategy == "tokenize":
            return strategy, self.vault.tokenize(finding.kind, finding.value)
        return "remove", ""

    def redact(self, text: str) -> RedactionResult:
        """Scan ``text`` and apply configured redaction rules cleanly."""
        findings = self.detector.detect(text)
        if not findings:
            return RedactionResult(redacted_text=text, entries=(), counts_by_type={})

        pieces: list[str] = []
        entries: list[RedactionEntry] = []
        counts: dict[str, int] = {}
        cursor = 0

        for finding in findings:
            pieces.append(text[cursor : finding.start])
            strategy, replacement = self._replace(finding)
            pieces.append(replacement)
            entries.append(
                RedactionEntry(
                    kind=finding.kind,
                    start=finding.start,
                    end=finding.end,
                    strategy=strategy,
                    replacement=replacement,
                )
            )
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
            cursor = finding.end

        pieces.append(text[cursor:])
        return RedactionResult(
            redacted_text="".join(pieces),
            entries=tuple(entries),
            counts_by_type=counts,
        )

    def redact_mapping(self, data: Mapping[str, object]) -> dict[str, object]:
        """Recursively redact string values inside nested dicts/lists."""
        def _walk(value: object) -> object:
            if isinstance(value, str):
                return self.redact(value).redacted_text
            if isinstance(value, dict):
                return {k: _walk(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_walk(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_walk(item) for item in value)
            return value

        return {key: _walk(val) for key, val in data.items()}
