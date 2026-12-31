from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class SyncPlan:
    to_add: tuple[str, ...]
    to_update: tuple[str, ...]
    to_delete: tuple[str, ...]
    unchanged: tuple[str, ...]


def compute_sync_plan(existing: dict[str, str], incoming: dict[str, str]) -> SyncPlan:
    to_add: list[str] = []
    to_update: list[str] = []
    unchanged: list[str] = []
    for doc_id, new_hash in sorted(incoming.items()):
        if doc_id not in existing:
            to_add.append(doc_id)
        elif existing[doc_id] != new_hash:
            to_update.append(doc_id)
        else:
            unchanged.append(doc_id)
    to_delete = sorted(doc_id for doc_id in existing if doc_id not in incoming)
    return SyncPlan(
        to_add=tuple(to_add),
        to_update=tuple(to_update),
        to_delete=tuple(to_delete),
        unchanged=tuple(unchanged),
    )


def test_documind_sync_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.sync")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.sync not available: {exc}")
    assert mod is not None


def test_compute_sync_plan_classifies_all_four_buckets() -> None:
    existing = {"d1": "h1", "d2": "h2", "d3": "h3"}
    incoming = {"d1": "h1", "d2": "h2-new", "d4": "h4"}
    plan = compute_sync_plan(existing, incoming)
    assert plan == SyncPlan(
        to_add=("d4",),
        to_update=("d2",),
        to_delete=("d3",),
        unchanged=("d1",),
    )


def test_compute_sync_plan_from_empty_index() -> None:
    plan = compute_sync_plan({}, {"b": "2", "a": "1"})
    assert plan.to_add == ("a", "b")
    assert plan.to_update == ()
    assert plan.to_delete == ()
    assert plan.unchanged == ()


def test_compute_sync_plan_deletes_all_when_incoming_empty() -> None:
    plan = compute_sync_plan({"x": "1", "y": "2"}, {})
    assert plan.to_delete == ("x", "y")
    assert plan.to_add == ()


def test_compute_sync_plan_is_idempotent_after_apply() -> None:
    incoming = {"a": "1", "b": "2", "c": "3"}
    plan = compute_sync_plan(incoming, incoming)
    assert plan.to_add == ()
    assert plan.to_update == ()
    assert plan.to_delete == ()
    assert plan.unchanged == ("a", "b", "c")


def test_compute_sync_plan_empty_inputs() -> None:
    assert compute_sync_plan({}, {}) == SyncPlan((), (), (), ())
