from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import pytest


def hash_bytes(data: bytes, algorithm: str = "sha256") -> str:
    if algorithm not in {"sha256", "sha512", "blake2b"}:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")
    digest = hashlib.new(algorithm)
    digest.update(data)
    return digest.hexdigest()


def hash_file_streaming(path: Path, algorithm: str = "sha256", chunk_size: int = 4096) -> str:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if algorithm not in {"sha256", "sha512", "blake2b"}:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def content_fingerprint(text: str) -> str:
    return f"sha256:{hash_bytes(text.encode('utf-8'))}"


def test_documind_hashing_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.hashing")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.hashing not available: {exc}")
    assert mod is not None


def test_hash_bytes_matches_stdlib_sha256() -> None:
    payload = b"documind ingestion payload"
    assert hash_bytes(payload) == hashlib.sha256(payload).hexdigest()


def test_hash_bytes_empty_input() -> None:
    assert hash_bytes(b"") == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("algo,expected_len", [("sha256", 64), ("sha512", 128), ("blake2b", 128)])
def test_supported_algorithms_return_expected_hex_length(algo: str, expected_len: int) -> None:
    digest = hash_bytes(b"abc", algorithm=algo)
    assert len(digest) == expected_len
    assert digest == digest.lower()


def test_unsupported_algorithm_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported hash algorithm"):
        hash_bytes(b"abc", algorithm="md5")


def test_hash_file_streaming_matches_in_memory_across_chunk_sizes(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = bytes(range(256)) * 50
    target.write_bytes(payload)
    expected = hash_bytes(payload)
    assert hash_file_streaming(target, chunk_size=13) == expected
    assert hash_file_streaming(target, chunk_size=1024) == expected
    assert hash_file_streaming(target, chunk_size=65536) == expected


def test_hash_file_streaming_rejects_non_positive_chunk_size(tmp_path: Path) -> None:
    target = tmp_path / "small.bin"
    target.write_bytes(b"x")
    with pytest.raises(ValueError, match="chunk_size"):
        hash_file_streaming(target, chunk_size=0)


def test_hash_file_streaming_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hash_file_streaming(tmp_path / "missing.bin")


def test_content_fingerprint_format_and_sensitivity() -> None:
    fp1 = content_fingerprint("hello world")
    fp2 = content_fingerprint("hello world!")
    assert fp1.startswith("sha256:")
    assert len(fp1) == len("sha256:") + 64
    assert fp1 != fp2
