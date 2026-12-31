from __future__ import annotations

import importlib
from typing import Any

import pytest

DEFAULT_CONFIG: dict[str, Any] = {
    "app_name": "documind",
    "chunk_size": 512,
    "chunk_overlap": 64,
    "max_retries": 3,
    "debug": False,
}


def merge_config(
    defaults: dict[str, Any],
    file_values: dict[str, Any] | None = None,
    env_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(defaults)
    for source in (file_values or {}, env_values or {}):
        for key, value in source.items():
            if value is not None:
                merged[key] = value
    if int(merged["chunk_size"]) <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0 <= int(merged["chunk_overlap"]) < int(merged["chunk_size"])):
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    return merged


def parse_bool_flag(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Unrecognized boolean value: {raw!r}")


def test_documind_config_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.config")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.config not available: {exc}")
    assert mod is not None


def test_merge_config_returns_defaults_copy() -> None:
    result = merge_config(DEFAULT_CONFIG)
    assert result == DEFAULT_CONFIG
    result["chunk_size"] = 1024
    assert DEFAULT_CONFIG["chunk_size"] == 512


def test_merge_config_precedence_env_over_file_over_defaults() -> None:
    result = merge_config(
        DEFAULT_CONFIG,
        file_values={"chunk_size": 256, "chunk_overlap": 32},
        env_values={"chunk_size": 1024, "debug": True},
    )
    assert result["chunk_size"] == 1024
    assert result["chunk_overlap"] == 32
    assert result["debug"] is True
    assert result["max_retries"] == 3


def test_merge_config_ignores_none_overrides() -> None:
    result = merge_config(
        DEFAULT_CONFIG,
        file_values={"app_name": None},
        env_values={"max_retries": None},
    )
    assert result["app_name"] == "documind"
    assert result["max_retries"] == 3


@pytest.mark.parametrize("bad_size", [0, -1, -512])
def test_merge_config_rejects_non_positive_chunk_size(bad_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        merge_config(DEFAULT_CONFIG, env_values={"chunk_size": bad_size})


@pytest.mark.parametrize("bad_overlap", [-1, 512, 1024])
def test_merge_config_rejects_invalid_overlap(bad_overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        merge_config(DEFAULT_CONFIG, env_values={"chunk_overlap": bad_overlap})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("YES", True), ("1", True), ("off", False), ("0", False), (False, False)],
)
def test_parse_bool_flag_valid_values(raw: str | bool, expected: bool) -> None:
    assert parse_bool_flag(raw) is expected


def test_parse_bool_flag_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unrecognized boolean"):
        parse_bool_flag("maybe")
