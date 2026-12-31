"""Smoke tests for documind.core modules."""

from __future__ import annotations

import pytest

core = pytest.importorskip("documind.core")


def test_core_module_exports_symbols() -> None:
    exported = [name for name in dir(core) if not name.startswith("_")]
    assert len(exported) > 0


def test_core_config_if_present() -> None:
    config_mod = pytest.importorskip("documind.core.config")
    assert config_mod is not None
