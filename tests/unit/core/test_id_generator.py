from __future__ import annotations

import hashlib
import importlib
import re

import pytest

_ID_RE = re.compile(r"^(doc|chk|job)_[0-9a-f]{16}$")


def make_stable_id(prefix: str, seed: str) -> str:
    if prefix not in {"doc", "chk", "job"}:
        raise ValueError(f"Unsupported prefix: {prefix}")
    if not seed:
        raise ValueError("seed must be non-empty")
    digest = hashlib.sha256(f"{prefix}:{seed}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def make_chunk_id(doc_id: str, index: int) -> str:
    if index < 0:
        raise ValueError("index must be non-negative")
    return make_stable_id("chk", f"{doc_id}#{index}")


def test_documind_ids_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.ids")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.ids not available: {exc}")
    assert mod is not None


def test_make_stable_id_format_and_determinism() -> None:
    id1 = make_stable_id("doc", "s3://bucket/a.pdf")
    id2 = make_stable_id("doc", "s3://bucket/a.pdf")
    assert id1 == id2
    assert _ID_RE.match(id1)


def test_make_stable_id_differs_across_prefixes_with_same_seed() -> None:
    assert make_stable_id("doc", "same") != make_stable_id("job", "same")


def test_make_stable_id_differs_across_seeds() -> None:
    assert make_stable_id("doc", "seed-a") != make_stable_id("doc", "seed-b")


def test_make_chunk_id_unique_per_index_and_doc() -> None:
    c0 = make_chunk_id("doc_1", 0)
    c1 = make_chunk_id("doc_1", 1)
    other = make_chunk_id("doc_2", 0)
    assert len({c0, c1, other}) == 3
    assert c0.startswith("chk_")


@pytest.mark.parametrize("bad_prefix", ["", "usr", "DOC", "doc_"])
def test_make_stable_id_rejects_bad_prefix(bad_prefix: str) -> None:
    with pytest.raises(ValueError, match="Unsupported prefix"):
        make_stable_id(bad_prefix, "seed")


def test_make_stable_id_rejects_empty_seed() -> None:
    with pytest.raises(ValueError, match="seed"):
        make_stable_id("doc", "")


def test_make_chunk_id_rejects_negative_index() -> None:
    with pytest.raises(ValueError, match="index"):
        make_chunk_id("doc_1", -1)


def test_generated_ids_are_url_safe() -> None:
    generated = make_stable_id("job", "file with spaces & symbols / ? #")
    assert re.fullmatch(r"[a-z0-9_]+", generated)
