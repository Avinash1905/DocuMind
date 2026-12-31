"""Provider-agnostic LLM adapter with deterministic extractive fallback."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from documind.qa.prompts import estimate_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_BLOCK_RE = re.compile(r"\[(\d+)\]\s*(?:\([^)]*\))?\s*\n?(.*?)(?=\n\n\[\d+\]|\Z)", re.DOTALL)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what",
        "when", "where", "which", "who", "why", "with", "does", "did", "do",
    }
)


class ProviderError(RuntimeError):
    """Error raised by an LLM provider invocation."""

    def __init__(self, message: str, *, provider: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


@dataclass(frozen=True)
class LLMRequest:
    """Normalized input payload sent to an LLM provider."""

    system_prompt: str
    user_prompt: str
    model: str = "default"
    temperature: float = 0.0
    max_output_tokens: int = 512
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized completion payload returned by an LLM provider."""

    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    used_fallback: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def total_tokens(self) -> int:
        """Total estimated or reported token usage."""
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(Protocol):
    """Structural interface implemented by all DocuMind LLM backends."""

    @property
    def name(self) -> str:
        """Stable identifier for logging and routing."""
        ...

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion for the given request."""
        ...


def _tokenize_keywords(text: str) -> set[str]:
    return {
        word.lower()
        for word in _WORD_RE.findall(text)
        if len(word) > 2 and word.lower() not in _STOPWORDS
    }


def _extract_question_and_blocks(user_prompt: str) -> tuple[str, list[tuple[str, str]]]:
    question = ""
    if "Question:" in user_prompt:
        after_q = user_prompt.split("Question:", 1)[1]
        question = after_q.split("\n", 1)[0].strip()
    else:
        question = user_prompt.splitlines()[0].strip() if user_prompt.strip() else ""

    blocks = [(m.group(1), m.group(2).strip()) for m in _BLOCK_RE.finditer(user_prompt)]
    if not blocks and user_prompt.strip():
        blocks = [("1", user_prompt.strip())]
    return question, blocks


class DeterministicFallbackProvider:
    """Zero-dependency extractive responder used when external LLMs fail.

    Scores sentences from numbered evidence blocks against question keywords
    and synthesizes a cited, deterministic response.
    """

    def __init__(self, *, max_sentences: int = 3, model: str = "extractive-v1") -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self._max_sentences = max_sentences
        self._model = model

    @property
    def name(self) -> str:
        return "deterministic-fallback"

    def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        question, blocks = _extract_question_and_blocks(request.user_prompt)
        q_tokens = _tokenize_keywords(question)

        scored: list[tuple[float, int, str, str]] = []
        order = 0
        for cite_id, body in blocks:
            for raw in _SENTENCE_SPLIT_RE.split(body):
                sentence = " ".join(raw.split())
                if len(sentence) < 12:
                    continue
                s_tokens = _tokenize_keywords(sentence)
                overlap = len(q_tokens & s_tokens) if q_tokens else 0
                density = overlap / max(1, len(q_tokens))
                score = density + (0.01 * overlap)
                scored.append((score, -order, cite_id, sentence))
                order += 1

        if not scored:
            answer = "Insufficient evidence was provided to answer the question."
        else:
            scored.sort(reverse=True)
            best = [item for item in scored if item[0] > 0][: self._max_sentences]
            if not best:
                answer = (
                    "No directly matching evidence was found in the retrieved passages "
                    f"[{scored[0][2]}]."
                )
            else:
                answer = " ".join(f"{sentence} [{cite_id}]" for _, _, cite_id, sentence in best)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=answer,
            provider=self.name,
            model=self._model,
            prompt_tokens=estimate_tokens(request.system_prompt + request.user_prompt),
            completion_tokens=estimate_tokens(answer),
            latency_ms=round(elapsed_ms, 3),
            used_fallback=True,
        )


class CallableProvider:
    """Adapter wrapping a simple Python callable as an ``LLMProvider``."""

    def __init__(
        self,
        name: str,
        fn: Callable[[LLMRequest], str],
        *,
        model: str = "callable",
    ) -> None:
        self._name = name
        self._fn = fn
        self._model = model

    @property
    def name(self) -> str:
        return self._name

    def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        text = self._fn(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            provider=self._name,
            model=request.model if request.model != "default" else self._model,
            prompt_tokens=estimate_tokens(request.system_prompt + request.user_prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=round(elapsed_ms, 3),
        )


@dataclass
class ProviderHealth:
    """Rolling error counters for a single provider in a router."""

    consecutive_failures: int = 0
    total_calls: int = 0
    total_failures: int = 0
    disabled_until: float = 0.0


class FallbackRouter:
    """Try providers in order with simple circuit-breaker cooldown and fallback."""

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        fallback: LLMProvider | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._providers = list(providers)
        self._fallback = fallback or DeterministicFallbackProvider()
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock
        self._health: dict[str, ProviderHealth] = {}

    def health_snapshot(self) -> dict[str, ProviderHealth]:
        """Return a shallow copy of current provider health counters."""
        return {name: ProviderHealth(**vars(state)) for name, state in self._health.items()}

    def _state(self, name: str) -> ProviderHealth:
        return self._health.setdefault(name, ProviderHealth())

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Invoke primary providers in order, degrading cleanly to fallback."""
        warnings: list[str] = []
        now = self._clock()

        for provider in self._providers:
            state = self._state(provider.name)
            if state.disabled_until > now:
                warnings.append(f"{provider.name}: circuit open")
                continue
            state.total_calls += 1
            try:
                response = provider.generate(request)
                state.consecutive_failures = 0
                if warnings:
                    return LLMResponse(
                        text=response.text,
                        provider=response.provider,
                        model=response.model,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        latency_ms=response.latency_ms,
                        used_fallback=response.used_fallback,
                        warnings=tuple(warnings),
                    )
                return response
            except Exception as exc:
                state.total_failures += 1
                state.consecutive_failures += 1
                if state.consecutive_failures >= self._failure_threshold:
                    state.disabled_until = now + self._cooldown_seconds
                warnings.append(f"{provider.name}: {type(exc).__name__}: {exc}")

        fallback_response = self._fallback.generate(request)
        return LLMResponse(
            text=fallback_response.text,
            provider=fallback_response.provider,
            model=fallback_response.model,
            prompt_tokens=fallback_response.prompt_tokens,
            completion_tokens=fallback_response.completion_tokens,
            latency_ms=fallback_response.latency_ms,
            used_fallback=True,
            warnings=tuple(warnings + list(fallback_response.warnings)),
        )
