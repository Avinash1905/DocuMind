"""Synthetic QA benchmark harness with latency stats and regression diffs."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

from documind.qa.rag_eval import RAGEvaluator, RAGSample


@dataclass(frozen=True)
class BenchmarkCase:
    """Single synthetic QA benchmark test case."""

    case_id: str
    question: str
    expected_answer: str
    relevant_chunk_ids: tuple[str, ...]
    category: str = "factoid"


@dataclass(frozen=True)
class CaseResult:
    """Recorded output and timing for a single executed benchmark case."""

    case_id: str
    category: str
    latency_ms: float
    faithfulness: float
    answer_relevance: float
    reference_f1: float
    retrieval_recall: float
    answer: str


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated benchmark report across all test cases."""

    suite_name: str
    case_count: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_faithfulness: float
    mean_relevance: float
    mean_f1: float
    mean_recall: float
    cases: tuple[CaseResult, ...]

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the benchmark report to JSON."""
        return json.dumps(asdict(self), indent=indent)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary table for CI or PR comments."""
        lines = [
            f"## QA Benchmark: {self.suite_name}",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Cases | {self.case_count} |",
            f"| Latency p50 / p95 / p99 (ms) | {self.p50_latency_ms:.2f} / {self.p95_latency_ms:.2f} / {self.p99_latency_ms:.2f} |",
            f"| Mean Faithfulness | {self.mean_faithfulness:.4f} |",
            f"| Mean Answer Relevance | {self.mean_relevance:.4f} |",
            f"| Mean Reference F1 | {self.mean_f1:.4f} |",
            f"| Mean Retrieval Recall | {self.mean_recall:.4f} |",
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class RegressionDelta:
    """Metric comparison between a baseline and candidate benchmark run."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    regressed: bool


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile ``q`` in ``[0, 100]``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, q)) / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def generate_synthetic_suite() -> tuple[dict[str, str], tuple[BenchmarkCase, ...]]:
    """Build a deterministic in-memory document corpus and paired QA test cases."""
    corpus = {
        "policy_retention_1": "Standard workspace documents are retained for 365 days before archival.",
        "policy_retention_2": "Legal hold overrides automated retention deletion until counsel releases it.",
        "security_auth_1": "API keys expire after 90 days and require SHA-256 hash verification.",
        "security_mfa_1": "Workspace administrators must enable hardware security keys for SSO login.",
        "billing_quota_1": "Enterprise workspaces support up to 100000 indexed documents per tenant.",
        "workflow_sla_1": "Critical ingestion pipelines have a 15 minute processing SLA target.",
    }
    cases = (
        BenchmarkCase(
            "syn-01",
            "How long are standard workspace documents retained?",
            "Standard workspace documents are retained for 365 days before archival.",
            ("policy_retention_1",),
            "retention",
        ),
        BenchmarkCase(
            "syn-02",
            "What happens when a legal hold is active?",
            "Legal hold overrides automated retention deletion until counsel releases it.",
            ("policy_retention_2",),
            "compliance",
        ),
        BenchmarkCase(
            "syn-03",
            "When do API keys expire?",
            "API keys expire after 90 days and require SHA-256 hash verification.",
            ("security_auth_1",),
            "security",
        ),
        BenchmarkCase(
            "syn-04",
            "What is the SLA target for critical ingestion pipelines?",
            "Critical ingestion pipelines have a 15 minute processing SLA target.",
            ("workflow_sla_1",),
            "operations",
        ),
    )
    return corpus, cases


RunnerFn = Callable[[str], tuple[str, Sequence[str], Sequence[str]]]
"""Callable taking a question and returning (answer, context_texts, context_ids)."""


class BenchmarkHarness:
    """Execute synthetic QA benchmark suites and detect quality regressions."""

    def __init__(self, *, evaluator: RAGEvaluator | None = None) -> None:
        self.evaluator = evaluator or RAGEvaluator()

    def run(
        self,
        suite_name: str,
        cases: Sequence[BenchmarkCase],
        runner: RunnerFn,
    ) -> BenchmarkReport:
        """Execute each case via ``runner`` and return an aggregated report."""
        results: list[CaseResult] = []
        latencies: list[float] = []

        for case in cases:
            start = time.perf_counter()
            answer, ctx_texts, ctx_ids = runner(case.question)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

            score = self.evaluator.evaluate_sample(
                RAGSample(
                    sample_id=case.case_id,
                    question=case.question,
                    answer=answer,
                    contexts=tuple(ctx_texts),
                    reference_answer=case.expected_answer,
                )
            )
            relevant = set(case.relevant_chunk_ids)
            retrieved = set(ctx_ids)
            recall = len(relevant & retrieved) / len(relevant) if relevant else 1.0

            results.append(
                CaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    latency_ms=round(elapsed_ms, 3),
                    faithfulness=score.faithfulness,
                    answer_relevance=score.answer_relevance,
                    reference_f1=score.reference_f1 or 0.0,
                    retrieval_recall=round(recall, 4),
                    answer=answer,
                )
            )

        n = len(results)
        return BenchmarkReport(
            suite_name=suite_name,
            case_count=n,
            p50_latency_ms=round(percentile(latencies, 50), 3),
            p95_latency_ms=round(percentile(latencies, 95), 3),
            p99_latency_ms=round(percentile(latencies, 99), 3),
            mean_faithfulness=round(sum(r.faithfulness for r in results) / n, 4) if n else 0.0,
            mean_relevance=round(sum(r.answer_relevance for r in results) / n, 4) if n else 0.0,
            mean_f1=round(sum(r.reference_f1 for r in results) / n, 4) if n else 0.0,
            mean_recall=round(sum(r.retrieval_recall for r in results) / n, 4) if n else 0.0,
            cases=tuple(results),
        )

    @staticmethod
    def compare(
        baseline: BenchmarkReport,
        candidate: BenchmarkReport,
        *,
        tolerance: float = 0.02,
    ) -> tuple[RegressionDelta, ...]:
        """Compare quality metrics and flag drops exceeding ``tolerance``."""
        pairs = (
            ("mean_faithfulness", baseline.mean_faithfulness, candidate.mean_faithfulness),
            ("mean_relevance", baseline.mean_relevance, candidate.mean_relevance),
            ("mean_f1", baseline.mean_f1, candidate.mean_f1),
            ("mean_recall", baseline.mean_recall, candidate.mean_recall),
        )
        deltas: list[RegressionDelta] = []
        for metric, base_val, cand_val in pairs:
            diff = round(cand_val - base_val, 4)
            deltas.append(
                RegressionDelta(
                    metric=metric,
                    baseline=base_val,
                    candidate=cand_val,
                    delta=diff,
                    regressed=diff < -abs(tolerance),
                )
            )
        return tuple(deltas)
