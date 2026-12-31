"""Contract clause segmentation, obligation mining, and risk-flag extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(slots=True)
class Obligation:
    """Actionable duty or prohibition extracted from a contract sentence."""

    actor: str
    modality: str
    action: str
    clause_id: str
    is_prohibition: bool = False
    deadline: str = ""


@dataclass(slots=True)
class Clause:
    """Numbered section within a contract document."""

    clause_id: str
    title: str
    text: str
    category: str = "general"
    risk_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ParsedContract:
    """Structured contract representation produced by `ContractExtractor`."""

    title: str = ""
    effective_date: str = ""
    parties: list[str] = field(default_factory=list)
    clauses: list[Clause] = field(default_factory=list)
    obligations: list[Obligation] = field(default_factory=list)
    governing_law: str = ""


class ContractExtractor:
    """Segment contracts into clauses, extract obligations, and tag risk flags."""

    _SECTION_RE = re.compile(
        r"^(?:section\s+|article\s+)?(?P<id>\d+(?:\.\d+)*)[.)]?\s+(?P<title>[A-Z][A-Za-z0-9 ,&/'-]{1,70}?)(?:\.\s+|\s*$)",
        re.IGNORECASE,
    )
    _EFFECTIVE_RE = re.compile(
        r"effective\s+(?:date|as\s+of)\s*[:\-]?\s*([A-Z][a-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})",
        re.IGNORECASE,
    )
    _PARTY_RE = re.compile(
        r"between\s+(.+?)\s+and\s+(.+?)(?:,|\.|;|\(|hereafter|hereinafter)",
        re.IGNORECASE,
    )
    _GOV_LAW_RE = re.compile(
        r"governed\s+by\s+the\s+laws\s+of\s+(?:the\s+State\s+of\s+)?([A-Za-z ]{2,40}?)(?:,|\.|without)",
        re.IGNORECASE,
    )
    _OBLIGATION_RE = re.compile(
        r"\b(?P<actor>(?:the\s+)?[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\s+"
        r"(?P<modal>shall\s+not|must\s+not|may\s+not|shall|must|agrees?\s+to|is\s+required\s+to)\s+"
        r"(?P<action>[^.;]+)",
    )
    _DEADLINE_RE = re.compile(
        r"\b(?:within|no\s+later\s+than|at\s+least)\s+(\d+\s+(?:business\s+)?(?:days?|months?|years?))",
        re.IGNORECASE,
    )
    _CATEGORIES: dict[str, tuple[str, ...]] = {
        "confidentiality": ("confidential", "non-disclosure", "nda", "trade secret"),
        "indemnification": ("indemnif", "hold harmless"),
        "limitation_of_liability": ("limitation of liability", "consequential damages", "liability cap"),
        "termination": ("termination", "terminate", "for cause", "convenience"),
        "payment": ("payment", "fees", "invoice", "compensation", "net "),
        "intellectual_property": ("intellectual property", "copyright", "patent", "ownership", "license"),
        "governing_law": ("governing law", "jurisdiction", "venue", "arbitration"),
        "warranty": ("warranty", "warranties", "as-is", "disclaimer"),
    }
    _RISK_KEYWORDS: dict[str, str] = {
        "unlimited liability": "unlimited_liability",
        "auto-renew": "auto_renewal",
        "automatically renew": "auto_renewal",
        "indemnify": "indemnity",
        "sole discretion": "sole_discretion",
        "non-compete": "non_compete",
        "exclusive": "exclusivity",
        "liquidated damages": "liquidated_damages",
        "waives": "rights_waiver",
    }

    def extract(self, text: str) -> ParsedContract:
        """Parse raw contract text into clauses, parties, dates, and obligations."""
        cleaned = text.replace("\r\n", "\n").strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        contract = ParsedContract(title=lines[0] if lines else "")

        eff = self._EFFECTIVE_RE.search(cleaned)
        if eff:
            contract.effective_date = eff.group(1).strip()

        party_match = self._PARTY_RE.search(cleaned)
        if party_match:
            contract.parties = [
                party_match.group(1).strip(" \"'"),
                party_match.group(2).strip(" \"'"),
            ]

        law_match = self._GOV_LAW_RE.search(cleaned)
        if law_match:
            contract.governing_law = law_match.group(1).strip()

        contract.clauses = self._segment_clauses(lines)
        for clause in contract.clauses:
            clause.category = self._classify_clause(clause.title, clause.text)
            clause.risk_flags = self._detect_risks(clause.text)
            contract.obligations.extend(self._extract_obligations(clause))

        return contract

    def _segment_clauses(self, lines: list[str]) -> list[Clause]:
        clauses: list[Clause] = []
        current_id = ""
        current_title = ""
        current_body: list[str] = []

        def flush() -> None:
            if current_id or current_body:
                clauses.append(
                    Clause(
                        clause_id=current_id or str(len(clauses) + 1),
                        title=current_title or "Preamble",
                        text=" ".join(current_body).strip(),
                    )
                )

        for line in lines:
            match = self._SECTION_RE.match(line)
            if match:
                flush()
                current_id = match.group("id")
                current_title = match.group("title").strip(" .:-")
                remainder = line[match.end():].strip()
                current_body = [remainder] if remainder else []
            else:
                current_body.append(line)
        flush()
        return clauses

    def _classify_clause(self, title: str, text: str) -> str:
        haystack = f"{title} {text[:250]}".lower()
        for category, keywords in self._CATEGORIES.items():
            if any(kw in haystack for kw in keywords):
                return category
        return "general"

    def _detect_risks(self, text: str) -> list[str]:
        low = text.lower()
        flags: list[str] = []
        for phrase, tag in self._RISK_KEYWORDS.items():
            if phrase in low and tag not in flags:
                flags.append(tag)
        return flags

    def _extract_obligations(self, clause: Clause) -> list[Obligation]:
        obligations: list[Obligation] = []
        for match in self._OBLIGATION_RE.finditer(clause.text):
            modal = re.sub(r"\s+", " ", match.group("modal").lower()).strip()
            action = match.group("action").strip()
            deadline_match = self._DEADLINE_RE.search(action)
            obligations.append(
                Obligation(
                    actor=match.group("actor").strip(),
                    modality=modal,
                    action=action,
                    clause_id=clause.clause_id,
                    is_prohibition="not" in modal,
                    deadline=deadline_match.group(1) if deadline_match else "",
                )
            )
        return obligations
