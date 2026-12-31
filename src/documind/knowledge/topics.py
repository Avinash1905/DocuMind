"""TF-IDF and RAKE unsupervised keyphrase and topic extraction."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

from documind.knowledge.base import tokenize_terms

_RAKE_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
        "during", "each", "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
        "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours",
    }
)
_PHRASE_SPLIT_RE = re.compile(r"[.!?,;:\n()\[\]{}\"/\\|]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9'-]*")


@dataclass(slots=True, frozen=True)
class Keyphrase:
    """Extracted keyword or phrase with relevance score and source method."""

    phrase: str
    score: float
    method: str


class TFIDFExtractor:
    """Extract distinctive unigrams and bigrams using smoothed corpus TF-IDF."""

    def __init__(self, *, max_ngram: int = 2, min_df: int = 1) -> None:
        self.max_ngram = max(1, max_ngram)
        self.min_df = max(1, min_df)
        self._doc_freq: Counter[str] = Counter()
        self._doc_count: int = 0

    def _ngrams(self, text: str) -> list[str]:
        tokens = tokenize_terms(text, remove_stopwords=True, min_len=2)
        grams: list[str] = []
        for n in range(1, self.max_ngram + 1):
            for i in range(len(tokens) - n + 1):
                grams.append(" ".join(tokens[i : i + n]))
        return grams

    def fit(self, documents: Sequence[str]) -> TFIDFExtractor:
        """Compute document frequencies across a corpus."""
        self._doc_freq.clear()
        self._doc_count = len(documents)
        for doc in documents:
            unique = set(self._ngrams(doc))
            self._doc_freq.update(unique)
        return self

    def extract(self, text: str, *, top_k: int = 10) -> list[Keyphrase]:
        """Score and return the top-k TF-IDF keyphrases for `text`."""
        grams = self._ngrams(text)
        if not grams:
            return []
        counts = Counter(grams)
        total = len(grams)
        n_docs = max(self._doc_count, 1)

        scored: list[Keyphrase] = []
        for gram, freq in counts.items():
            df = self._doc_freq.get(gram, 0)
            if self._doc_count > 0 and df < self.min_df:
                continue
            tf = freq / total
            idf = math.log((1 + n_docs) / (1 + df)) + 1.0
            scored.append(Keyphrase(phrase=gram, score=round(tf * idf, 6), method="tfidf"))

        scored.sort(key=lambda kp: (-kp.score, kp.phrase))
        return scored[: max(0, top_k)]


class RAKEExtractor:
    """Rapid Automatic Keyword Extraction (RAKE) for single-document phrases."""

    def __init__(self, *, max_phrase_words: int = 4, min_word_len: int = 2) -> None:
        self.max_phrase_words = max(1, max_phrase_words)
        self.min_word_len = max(1, min_word_len)

    def extract(self, text: str, *, top_k: int = 10) -> list[Keyphrase]:
        """Extract ranked multi-word keyphrases from a single document."""
        candidates = self._candidate_phrases(text)
        if not candidates:
            return []

        word_freq: Counter[str] = Counter()
        word_degree: defaultdict[str, int] = defaultdict(int)
        for phrase in candidates:
            deg = len(phrase) - 1
            for word in phrase:
                word_freq[word] += 1
                word_degree[word] += deg

        word_score = {
            word: (word_degree[word] + freq) / freq
            for word, freq in word_freq.items()
        }

        phrase_scores: dict[str, float] = {}
        for phrase in candidates:
            key = " ".join(phrase)
            if key not in phrase_scores:
                phrase_scores[key] = sum(word_score[w] for w in phrase)

        results = [
            Keyphrase(phrase=phrase, score=round(score, 6), method="rake")
            for phrase, score in phrase_scores.items()
        ]
        results.sort(key=lambda kp: (-kp.score, kp.phrase))
        return results[: max(0, top_k)]

    def _candidate_phrases(self, text: str) -> list[list[str]]:
        phrases: list[list[str]] = []
        for segment in _PHRASE_SPLIT_RE.split(text):
            current: list[str] = []
            for raw_word in _WORD_RE.findall(segment.lower()):
                if raw_word in _RAKE_STOPWORDS or len(raw_word) < self.min_word_len or raw_word.isdigit():
                    if current:
                        phrases.append(current)
                        current = []
                else:
                    current.append(raw_word)
                    if len(current) >= self.max_phrase_words:
                        phrases.append(current)
                        current = []
            if current:
                phrases.append(current)
        return phrases


class TopicExtractor:
    """Combine TF-IDF and RAKE keyphrases with normalized reciprocal fusion."""

    def __init__(self) -> None:
        self._tfidf = TFIDFExtractor()
        self._rake = RAKEExtractor()

    def fit(self, documents: Sequence[str]) -> TopicExtractor:
        self._tfidf.fit(documents)
        return self

    def extract(self, text: str, *, top_k: int = 10) -> list[Keyphrase]:
        """Return fused keyphrases combining corpus specificity and phrase structure."""
        tfidf_hits = self._tfidf.extract(text, top_k=top_k * 2)
        rake_hits = self._rake.extract(text, top_k=top_k * 2)

        fused: defaultdict[str, float] = defaultdict(float)
        for rank, kp in enumerate(tfidf_hits, start=1):
            fused[kp.phrase] += 1.0 / (10 + rank)
        for rank, kp in enumerate(rake_hits, start=1):
            fused[kp.phrase] += 1.0 / (10 + rank)

        combined = [
            Keyphrase(phrase=phrase, score=round(score, 6), method="hybrid")
            for phrase, score in fused.items()
        ]
        combined.sort(key=lambda kp: (-kp.score, kp.phrase))
        return combined[: max(0, top_k)]
