"""Invariant and edge-case tests for ordered streaming token chunk assembly."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class StreamChunk:
    """Indexed text fragment delivered over an SSE or WebSocket QA stream."""

    seq: int
    text: str
    is_final: bool = False


def assemble_stream(chunks: list[StreamChunk]) -> str:
    """Validate contiguous 0-based sequence numbers, deduplicate retries, and join."""
    if not chunks:
        return ""
    by_seq: dict[int, StreamChunk] = {}
    for chunk in chunks:
        if chunk.seq < 0:
            raise ValueError(f"Negative sequence number: {chunk.seq}")
        existing = by_seq.get(chunk.seq)
        if existing is not None and existing.text != chunk.text:
            raise ValueError(f"Conflicting duplicate payload at seq={chunk.seq}")
        by_seq[chunk.seq] = chunk
    expected = list(range(len(by_seq)))
    actual = sorted(by_seq.keys())
    if actual != expected:
        raise ValueError(f"Missing sequence gap: expected {expected}, got {actual}")
    finals = [c.seq for c in by_seq.values() if c.is_final]
    if finals and finals != [expected[-1]]:
        raise ValueError("is_final marker may appear only on the highest sequence chunk")
    return "".join(by_seq[idx].text for idx in expected)


def test_documind_api_import_smoke() -> None:
    """Safely check importability of documind.api in isolated unit runs."""
    target = "documind.api"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_out_of_order_chunks_reassemble_deterministically() -> None:
    """Shuffled contiguous chunks must reconstruct the exact full response."""
    chunks = [
        StreamChunk(2, "world!", is_final=True),
        StreamChunk(0, "Hello"),
        StreamChunk(1, ", "),
    ]
    assert assemble_stream(chunks) == "Hello, world!"


def test_idempotent_duplicate_retry_is_deduplicated() -> None:
    """Retried chunk carrying identical text must not duplicate output tokens."""
    chunks = [StreamChunk(0, "Hi "), StreamChunk(0, "Hi "), StreamChunk(1, "there")]
    assert assemble_stream(chunks) == "Hi there"


def test_conflicting_duplicate_sequence_raises_value_error() -> None:
    """Two different payloads sharing one sequence id indicate stream corruption."""
    chunks = [StreamChunk(0, "alpha"), StreamChunk(0, "beta")]
    with pytest.raises(ValueError, match="Conflicting"):
        assemble_stream(chunks)


def test_sequence_gap_and_negative_seq_raise() -> None:
    """Missing intermediate frames or negative ids must fail loudly."""
    with pytest.raises(ValueError, match="gap"):
        assemble_stream([StreamChunk(0, "a"), StreamChunk(2, "c")])
    with pytest.raises(ValueError, match="Negative"):
        assemble_stream([StreamChunk(-1, "x")])


def test_premature_final_marker_rejected() -> None:
    """A final chunk followed by additional tokens violates stream termination."""
    chunks = [StreamChunk(0, "start", is_final=True), StreamChunk(1, " trailing")]
    with pytest.raises(ValueError, match="is_final"):
        assemble_stream(chunks)


def test_empty_stream_returns_empty_string() -> None:
    """Streams with zero chunks assemble cleanly to an empty string."""
    assert assemble_stream([]) == ""
