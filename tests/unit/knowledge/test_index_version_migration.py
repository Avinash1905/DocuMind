"""Unit tests for knowledge index manifest versioning and migration checks."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class IndexManifest:
    version: str
    schema_hash: str
    doc_count: int = 0


def parse_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(f"invalid semver: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def check_compatibility(current: IndexManifest, expected: IndexManifest) -> str:
    cur_v = parse_semver(current.version)
    exp_v = parse_semver(expected.version)
    if cur_v[0] > exp_v[0]:
        return "incompatible_future_major"
    if cur_v[0] < exp_v[0]:
        return "migration_required"
    if current.schema_hash != expected.schema_hash:
        return "rebuild_required"
    if cur_v[1] < exp_v[1]:
        return "minor_upgrade"
    return "compatible"


def init_manifest(version: str, schema_hash: str) -> IndexManifest:
    parse_semver(version)
    if not schema_hash.strip():
        raise ValueError("schema_hash must be non-empty")
    return IndexManifest(version=version, schema_hash=schema_hash, doc_count=0)


def test_documind_index_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.index")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.index not installed in this environment")
    assert mod.__name__ == "documind.knowledge.index"


def test_exact_match_and_patch_difference_are_compatible() -> None:
    cur = IndexManifest("1.2.1", "abc123", doc_count=10)
    exp = IndexManifest("1.2.4", "abc123", doc_count=0)
    assert check_compatibility(cur, exp) == "compatible"


def test_major_and_minor_version_transitions() -> None:
    assert check_compatibility(IndexManifest("1.0.0", "h"), IndexManifest("2.0.0", "h")) == "migration_required"
    assert check_compatibility(IndexManifest("3.0.0", "h"), IndexManifest("2.0.0", "h")) == "incompatible_future_major"
    assert check_compatibility(IndexManifest("1.1.0", "h"), IndexManifest("1.3.0", "h")) == "minor_upgrade"


def test_schema_hash_mismatch_triggers_rebuild() -> None:
    assert check_compatibility(IndexManifest("1.2.0", "old"), IndexManifest("1.2.0", "new")) == "rebuild_required"


@pytest.mark.parametrize("bad", ["1.2", "v1.2.3", "1.2.x", ""])
def test_invalid_semver_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="semver"):
        parse_semver(bad)


def test_init_manifest_starts_with_zero_docs() -> None:
    manifest = init_manifest("1.0.0", "deadbeef")
    assert manifest.doc_count == 0
    with pytest.raises(ValueError, match="schema_hash"):
        init_manifest("1.0.0", "   ")
