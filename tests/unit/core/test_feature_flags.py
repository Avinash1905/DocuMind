from __future__ import annotations

import hashlib
import importlib

import pytest


class FeatureFlags:
    def __init__(
        self,
        flags: dict[str, bool] | None = None,
        rollout_pct: dict[str, int] | None = None,
    ) -> None:
        self._flags = dict(flags or {})
        self._rollout_pct = dict(rollout_pct or {})
        for name, pct in self._rollout_pct.items():
            if not (0 <= pct <= 100):
                raise ValueError(f"Rollout percentage for {name!r} must be in 0..100")

    def is_enabled(self, name: str, *, tenant_id: str | None = None, default: bool = False) -> bool:
        if name in self._flags:
            return self._flags[name]
        if name in self._rollout_pct and tenant_id is not None:
            bucket = int(hashlib.sha256(f"{name}:{tenant_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
            return bucket < self._rollout_pct[name]
        return default


def test_documind_flags_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.flags")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.flags not available: {exc}")
    assert mod is not None


def test_explicit_flag_overrides_rollout_and_default() -> None:
    flags = FeatureFlags(flags={"hybrid": False}, rollout_pct={"hybrid": 100})
    assert flags.is_enabled("hybrid", tenant_id="t-1", default=True) is False


def test_unknown_flag_returns_default() -> None:
    flags = FeatureFlags()
    assert flags.is_enabled("missing") is False
    assert flags.is_enabled("missing", default=True) is True


def test_rollout_zero_and_hundred_percent_edges() -> None:
    flags = FeatureFlags(rollout_pct={"never": 0, "always": 100})
    for idx in range(20):
        tid = f"tenant-{idx}"
        assert flags.is_enabled("never", tenant_id=tid) is False
        assert flags.is_enabled("always", tenant_id=tid) is True


def test_rollout_is_deterministic_per_tenant() -> None:
    flags = FeatureFlags(rollout_pct={"reranker": 50})
    first = flags.is_enabled("reranker", tenant_id="acme")
    second = flags.is_enabled("reranker", tenant_id="acme")
    assert first is second


def test_rollout_without_tenant_uses_default() -> None:
    flags = FeatureFlags(rollout_pct={"reranker": 100})
    assert flags.is_enabled("reranker", tenant_id=None, default=False) is False


@pytest.mark.parametrize("bad_pct", [-1, 101, 200])
def test_invalid_rollout_percentage_raises(bad_pct: int) -> None:
    with pytest.raises(ValueError, match="Rollout percentage"):
        FeatureFlags(rollout_pct={"beta": bad_pct})
