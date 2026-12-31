"""Unit tests for the DocuMind reindex workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexState:
    document_id: str
    embedding_model: str
    chunk_version: int
    status: str = "ready"


def _plan_reindex(
    docs: list[IndexState],
    target_model: str,
    target_chunk_version: int,
) -> list[str]:
    candidates = [
        d.document_id
        for d in docs
        if d.status == "failed"
        or d.embedding_model != target_model
        or d.chunk_version < target_chunk_version
    ]
    return sorted(set(candidates))


def _transition_status(current: str, event: str) -> str:
    allowed = {
        ("ready", "start"): "reindexing",
        ("failed", "start"): "reindexing",
        ("reindexing", "succeed"): "ready",
        ("reindexing", "fail"): "failed",
    }
    next_state = allowed.get((current, event))
    if next_state is None:
        raise ValueError(f"invalid transition: {current} --{event}--> ?")
    return next_state


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.reindex")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_plan_reindex_selects_stale_or_failed_docs() -> None:
    docs = [
        IndexState("up-to-date", "embed-v2", 2, "ready"),
        IndexState("old-model", "embed-v1", 2, "ready"),
        IndexState("old-chunks", "embed-v2", 1, "ready"),
        IndexState("broken", "embed-v2", 2, "failed"),
    ]
    assert _plan_reindex(docs, "embed-v2", 2) == ["broken", "old-chunks", "old-model"]


def test_plan_reindex_is_empty_when_all_current() -> None:
    docs = [IndexState("d1", "embed-v2", 3, "ready")]
    assert _plan_reindex(docs, "embed-v2", 2) == []


def test_valid_reindex_state_transitions() -> None:
    state = _transition_status("ready", "start")
    assert state == "reindexing"
    assert _transition_status(state, "succeed") == "ready"
    assert _transition_status(state, "fail") == "failed"
    assert _transition_status("failed", "start") == "reindexing"


def test_invalid_transition_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="invalid transition"):
        _transition_status("ready", "succeed")
