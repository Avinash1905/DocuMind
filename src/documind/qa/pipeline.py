"""Multi-hop QA synthesis pipeline with iterative retrieval and traces."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from documind.qa.citations import CitationVerifier, SourcePassage, VerificationReport
from documind.qa.llm import LLMProvider, LLMRequest, LLMResponse
from documind.qa.prompts import ContextChunk, PromptRegistry, TokenBudgetPacker, build_default_registry

_CONJUNCTION_RE = re.compile(r"\b(?:and also|and then|and|as well as|versus|vs\.?)\b", re.IGNORECASE)
_QUESTION_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_FOLLOWUP_STOP = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "what", "when", "where", "which", "who", "why", "how",
    }
)


class Retriever(Protocol):
    """Minimal retriever contract consumed by the multi-hop QA pipeline."""

    def retrieve(self, query: str, *, top_k: int) -> Sequence[ContextChunk]:
        """Return up to ``top_k`` candidate chunks ranked for ``query``."""
        ...


@dataclass(frozen=True)
class HopTrace:
    """Audit record describing a single retrieval hop."""

    hop_number: int
    subquery: str
    retrieved_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    latency_ms: float


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime knobs for multi-hop retrieval and synthesis."""

    max_hops: int = 3
    top_k_per_hop: int = 4
    max_context_chunks: int = 8
    prompt_name: str = "qa_grounded"
    prompt_version: str | None = None
    support_threshold: float = 0.4


@dataclass(frozen=True)
class PipelineResult:
    """Complete synthesized answer plus grounding report and hop trace."""

    question: str
    answer: str
    sources: tuple[SourcePassage, ...]
    verification: VerificationReport
    hops: tuple[HopTrace, ...]
    llm_response: LLMResponse
    confidence: float
    dropped_chunk_ids: tuple[str, ...] = field(default_factory=tuple)


def decompose_query(question: str, *, max_parts: int = 3) -> list[str]:
    """Split compound questions into focused retrieval sub-queries."""
    cleaned = " ".join(question.strip().split())
    if not cleaned:
        return []
    raw_parts = [part.strip(" ?;,.") for part in _CONJUNCTION_RE.split(cleaned)]
    parts = [part for part in raw_parts if len(part.split()) >= 3]
    if len(parts) <= 1:
        return [cleaned]
    deduped: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(part)
        if len(deduped) >= max_parts:
            break
    return deduped


def _propose_followup(question: str, chunks: Sequence[ContextChunk]) -> str | None:
    """Derive a bridging query from high-salience terms seen in retrieved evidence."""
    q_terms = {w.lower() for w in _QUESTION_WORD_RE.findall(question)}
    counts: dict[str, int] = {}
    for chunk in chunks:
        for word in _QUESTION_WORD_RE.findall(chunk.text):
            low = word.lower()
            if len(low) <= 4 or low in _FOLLOWUP_STOP or low in q_terms:
                continue
            counts[low] = counts.get(low, 0) + 1
    if not counts:
        return None
    top_terms = [term for term, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    return f"{question.rstrip('?')} {' '.join(top_terms)}"


def _compute_confidence(
    verification: VerificationReport,
    used_fallback: bool,
    source_count: int,
) -> float:
    if source_count == 0:
        return 0.0
    score = (0.55 * verification.grounding_ratio) + (0.35 * verification.coverage_ratio)
    if not verification.dangling_indices:
        score += 0.10
    if used_fallback:
        score *= 0.90
    return round(max(0.0, min(1.0, score)), 4)


class MultiHopQAPipeline:
    """Orchestrate decomposition, iterative retrieval, packing, generation, and verification."""

    def __init__(
        self,
        retriever: Retriever,
        provider: LLMProvider,
        *,
        registry: PromptRegistry | None = None,
        packer: TokenBudgetPacker | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.registry = registry or build_default_registry()
        self.packer = packer or TokenBudgetPacker(max_tokens=2048, reserve_tokens=512)
        self.config = config or PipelineConfig()
        self.verifier = CitationVerifier(support_threshold=self.config.support_threshold)

    def _gather_evidence(self, question: str) -> tuple[list[ContextChunk], list[HopTrace]]:
        planned = decompose_query(question, max_parts=self.config.max_hops)
        collected: dict[str, ContextChunk] = {}
        traces: list[HopTrace] = []
        hop = 0

        while hop < self.config.max_hops and len(collected) < self.config.max_context_chunks:
            if hop < len(planned):
                subquery = planned[hop]
            else:
                followup = _propose_followup(question, list(collected.values()))
                if not followup:
                    break
                subquery = followup

            start = time.perf_counter()
            hits = list(self.retriever.retrieve(subquery, top_k=self.config.top_k_per_hop))
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            added: list[str] = []
            for chunk in hits:
                existing = collected.get(chunk.chunk_id)
                if existing is None:
                    collected[chunk.chunk_id] = chunk
                    added.append(chunk.chunk_id)
                elif chunk.score > existing.score:
                    collected[chunk.chunk_id] = chunk

            traces.append(
                HopTrace(
                    hop_number=hop + 1,
                    subquery=subquery,
                    retrieved_ids=tuple(c.chunk_id for c in hits),
                    added_ids=tuple(added),
                    latency_ms=round(elapsed_ms, 3),
                )
            )
            hop += 1
            if not added and hop >= len(planned):
                break

        ranked = sorted(collected.values(), key=lambda c: (-c.score, c.chunk_id))
        return ranked[: self.config.max_context_chunks], traces

    def run(self, question: str, *, extra_vars: dict[str, str] | None = None) -> PipelineResult:
        """Execute the full multi-hop QA workflow for ``question``."""
        if not question.strip():
            raise ValueError("question must be non-empty")

        evidence, traces = self._gather_evidence(question)
        packed = self.packer.pack(evidence)
        context_text = packed.format_blocks() if packed.items else "No relevant evidence retrieved."

        template = self.registry.get(self.config.prompt_name, self.config.prompt_version)
        variables: dict[str, object] = {"question": question, "context": context_text}
        if extra_vars:
            variables.update(extra_vars)
        system_prompt, user_prompt = template.render(variables)

        llm_response = self.provider.generate(
            LLMRequest(system_prompt=system_prompt, user_prompt=user_prompt)
        )
        sources = tuple(
            SourcePassage(
                index=idx,
                chunk_id=item.chunk_id,
                text=item.text,
                document_id=item.source,
            )
            for idx, item in enumerate(packed.items, start=1)
        )
        verification = self.verifier.verify(llm_response.text, sources)
        confidence = _compute_confidence(verification, llm_response.used_fallback, len(sources))

        return PipelineResult(
            question=question,
            answer=llm_response.text,
            sources=sources,
            verification=verification,
            hops=tuple(traces),
            llm_response=llm_response,
            confidence=confidence,
            dropped_chunk_ids=packed.dropped_ids,
        )
