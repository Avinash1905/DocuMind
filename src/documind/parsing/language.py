"""Document language detection and Unicode text normalization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
import unicodedata


@dataclass(slots=True)
class LanguageDetection:
    """Result of identifying the dominant language and script of a document."""

    language: str
    script: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)


_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "of", "to", "in", "is", "for", "that", "with", "as", "on", "be", "are", "this", "by"}),
    "es": frozenset({"el", "la", "de", "que", "y", "en", "un", "una", "por", "para", "con", "los", "las", "del", "es"}),
    "fr": frozenset({"le", "la", "les", "de", "des", "et", "est", "un", "une", "dans", "pour", "que", "qui", "sur", "avec"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "in", "den", "von", "zu", "mit", "ein", "eine", "für", "nicht", "auf"}),
    "it": frozenset({"il", "la", "di", "che", "e", "in", "un", "una", "per", "con", "del", "della", "sono", "gli", "nel"}),
    "pt": frozenset({"o", "a", "os", "as", "de", "do", "da", "e", "em", "um", "uma", "para", "com", "que", "não"}),
}

_DIACRITIC_HINTS: dict[str, str] = {
    "es": "ñáéíóú¿¡",
    "fr": "éèêëàâùûçœîï",
    "de": "äöüß",
    "it": "àèéìòù",
    "pt": "ãõçáéíóúâêô",
}

_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
    }
)


class LanguageDetector:
    """Detect script and dominant language using pure-stdlib heuristics."""

    _TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

    def detect(self, text: str) -> LanguageDetection:
        """Identify the dominant language and Unicode script of `text`."""
        if not text or not text.strip():
            return LanguageDetection(language="und", script="unknown", confidence=0.0)

        script = self._detect_script(text)
        if script == "han":
            return LanguageDetection(language="zh", script=script, confidence=0.9, scores={"zh": 0.9})
        if script == "hiragana_katakana":
            return LanguageDetection(language="ja", script=script, confidence=0.95, scores={"ja": 0.95})
        if script == "hangul":
            return LanguageDetection(language="ko", script=script, confidence=0.95, scores={"ko": 0.95})
        if script == "arabic":
            return LanguageDetection(language="ar", script=script, confidence=0.9, scores={"ar": 0.9})
        if script == "cyrillic":
            return LanguageDetection(language="ru", script=script, confidence=0.75, scores={"ru": 0.75})
        if script == "devanagari":
            return LanguageDetection(language="hi", script=script, confidence=0.85, scores={"hi": 0.85})

        tokens = [t.lower() for t in self._TOKEN_RE.findall(text)]
        if not tokens:
            return LanguageDetection(language="und", script=script, confidence=0.0)

        counts = Counter(tokens)
        total = len(tokens)
        raw_scores: dict[str, float] = {}
        lower_text = text.lower()
        for lang, stops in _STOPWORDS.items():
            sw_hits = sum(counts[w] for w in stops if w in counts)
            score = sw_hits / total
            hints = _DIACRITIC_HINTS.get(lang, "")
            if hints:
                diacritic_hits = sum(lower_text.count(ch) for ch in hints)
                score += min(0.15, diacritic_hits / max(len(lower_text), 1) * 4.0)
            raw_scores[lang] = score

        score_sum = sum(raw_scores.values())
        if score_sum == 0.0:
            return LanguageDetection(language="en", script=script, confidence=0.25, scores=raw_scores)

        normalized = {k: round(v / score_sum, 4) for k, v in raw_scores.items()}
        best_lang = max(normalized, key=normalized.__getitem__)
        return LanguageDetection(
            language=best_lang,
            script=script,
            confidence=normalized[best_lang],
            scores=normalized,
        )

    @staticmethod
    def _detect_script(text: str) -> str:
        counts: Counter[str] = Counter()
        for ch in text:
            if not ch.isalpha():
                continue
            code = ord(ch)
            if 0x0041 <= code <= 0x024F:
                counts["latin"] += 1
            elif 0x0400 <= code <= 0x04FF:
                counts["cyrillic"] += 1
            elif 0x0600 <= code <= 0x06FF:
                counts["arabic"] += 1
            elif 0x0900 <= code <= 0x097F:
                counts["devanagari"] += 1
            elif 0x3040 <= code <= 0x30FF:
                counts["hiragana_katakana"] += 1
            elif 0xAC00 <= code <= 0xD7AF:
                counts["hangul"] += 1
            elif 0x4E00 <= code <= 0x9FFF:
                counts["han"] += 1
        if not counts:
            return "unknown"
        if counts["hiragana_katakana"] >= 2:
            return "hiragana_katakana"
        return counts.most_common(1)[0][0]


class TextNormalizer:
    """Normalize extracted document text for indexing and downstream NLP."""

    _DEHYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
    _MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

    def __init__(
        self,
        *,
        unicode_form: str = "NFKC",
        dehyphenate: bool = True,
        strip_accents: bool = False,
        lowercase: bool = False,
    ) -> None:
        self.unicode_form = unicode_form
        self.dehyphenate = dehyphenate
        self.strip_accents = strip_accents
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:
        """Apply configured normalization stages to `text`."""
        if not text:
            return ""
        out = text.replace("\r\n", "\n").replace("\r", "\n")
        out = unicodedata.normalize(self.unicode_form, out)
        out = out.translate(_PUNCT_MAP)
        if self.dehyphenate:
            out = self._DEHYPHEN_RE.sub(r"\1\2", out)
        if self.strip_accents:
            out = "".join(
                ch for ch in unicodedata.normalize("NFKD", out) if not unicodedata.combining(ch)
            )
        lines = [self._MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
        out = self._MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
        if self.lowercase:
            out = out.lower()
        return out
