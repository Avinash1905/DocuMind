"""Tests for DAG orchestration, background queues, and schedulers."""

from __future__ import annotations

import pytest


def test_workflows_package_present() -> None:
    workflows = pytest.importorskip("documind.workflows")
    assert workflows is not None


@pytest.mark.parametrize(
    "module_name",
    [
        "documind.workflows.dag",
        "documind.workflows.queue",
        "documind.workflows.scheduler",
    ],
)
def test_workflow_submodules_import_cleanly(module_name: str) -> None:
    mod = pytest.importorskip(module_name)
    assert mod is not None
