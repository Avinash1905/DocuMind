"""Query normalization, synonym expansion, and pseudo-relevance feedback."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import re

from documind.knowledge.base import SearchHit, tokenize_terms

_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_PUNCT_CLEAN_RE = re.compile(r"[^\w\s\"'-]+")


@dataclass(slots=True)
class ExpandedQuery:
    """Normalized and enriched query representation for retrieval."""

    original: str
    normalized: str
    exact_phrases: list[str] = field(default_factory=list)
    base_terms: list[str] = field(default_factory=list)
    expanded_terms: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)

    @property
    def combined_query(self) -> str:
        """Return a single whitespace-joined string combining base and expansion terms."""
        all_terms = [*self.base_terms, *self.expanded_terms]
        return " ".join(dict.fromkeys(all_terms))


class SynonymDictionary:
    """Bidirectional synonym store for domain query expansion."""

    def __init__(self, groups: Sequence[Sequence[str]] | None = None) -> None:
        self._map: dict[str, set[str]] = {}
        if groups:
            for group in groups:
                self.add_group(group)

    def add_group(self, terms: Sequence[str]) -> None:
        """Register a mutually synonymous group of terms."""
        cleaned = [t.strip().lower() for t in terms if t.strip()]
        if len(cleaned) < 2:
            return
        for term in cleaned:
            bucket = self._map.setdefault(term, set())
            for other in cleaned:
                if other != term:
                    bucket.add(other)

    def lookup(self, term: str, *, max_synonyms: int = 2) -> list[str]:
        """Return up to `max_synonyms` registered synonyms for `term`."""
        hits = self._map.get(term.strip().lower(), set())
        return sorted(hits)[: max(0, max_synonyms)]


class QueryRewriter:
    """Normalize queries and generate expanded or multi-query retrieval plans."""

    _QUESTION_PREFIX_RE = re.compile(
        r"^(?:what\s+is|what\s+are|how\s+to|how\s+do\s+i|where\s+is|who\s+is|can\s+you\s+explain|please\s+find)\s+",
        re.IGNORECASE,
    )

    def __init__(
        self,
        synonyms: SynonymDictionary | None = None,
        *,
        max_expansions: int = 5,
        max_synonyms_per_term: int = 2,
    ) -> None:
        self.synonyms = synonyms or SynonymDictionary()
        self.max_expansions = max(0, max_expansions)
        self.max_synonyms_per_term = max(0, max_synonyms_per_term)

    def rewrite(self, query: str) -> ExpandedQuery:
        """Normalize a raw user query, extract exact phrases, and add synonyms."""
        raw = query.strip()
        phrases = [p.strip() for p in _QUOTED_PHRASE_RE.findall(raw) if p.strip()]
        stripped = _QUOTED_PHRASE_RE.sub(" ", raw)
        stripped = self._QUESTION_PREFIX_RE.sub("", stripped.strip())
        normalized = _PUNCT_CLEAN_RE.sub(" ", stripped)
        normalized = re.sub(r"\s+", " ", normalized).strip().lower()

        base_terms = list(dict.fromkeys(tokenize_terms(normalized, remove_stopwords=True, min_len=2)))
        expanded: list[str] = []
        seen = set(base_terms)

        for term in base_terms:
            for syn in self.synonyms.lookup(term, max_synonyms=self.max_synonyms_per_term):
                if syn not in seen:
                    seen.add(syn)
                    expanded.append(syn)
                if len(expanded) >= self.max_expansions:
                    break
            if len(expanded) >= self.max_expansions:
                break

        variants = self._build_variants(normalized, base_terms, expanded, phrases)
        return ExpandedQuery(
            original=raw,
            normalized=normalized,
            exact_phrases=phrases,
            base_terms=base_terms,
            expanded_terms=expanded,
            variants=variants,
        )

    def expand_with_feedback(
        self,
        query: str,
        initial_hits: Sequence[SearchHit],
        *,
        top_docs: int = 3,
        feedback_terms: int = 4,
    ) -> ExpandedQuery:
        """Augment a rewritten query using frequent terms from top initial hits."""
        plan = self.rewrite(query)
        if not initial_hits or top_docs <= 0 or feedback_terms <= 0:
            return plan

        existing = set(plan.base_terms) | set(plan.expanded_terms)
        counts: Counter[str] = Counter()
        for hit in initial_hits[:top_docs]:
            doc_terms = tokenize_terms(hit.text, remove_stopwords=True, min_len=3)
            for tok in set(doc_terms):
                if tok not in existing and not tok.isdigit():
                    counts[tok] += 1

        prf = [term for term, _ in counts.most_common(feedback_terms)]
        if prf:
            plan.expanded_terms.extend(prf)
            plan.variants.append(" ".join([*plan.base_terms, *prf]))
        return plan

    @staticmethod
    def _build_variants(
        normalized: str,
        base_terms: list[str],
        expanded: list[str],
        phrases: list[str],
    ) -> list[str]:
        variants: list[str] = []
        if normalized:
            variants.append(normalized)
        if expanded:
            variants.append(" ".join(dict.fromkeys([*base_terms, *expanded])))
        if phrases:
            phrase_query = " ".join([*phrases, *base_terms])
            variants.append(phrase_query.strip())
        return list(dict.fromkeys(v for v in variants if v))
