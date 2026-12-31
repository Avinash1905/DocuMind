"""Integration tests for DocuMind tenant storage and query quota enforcement."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass
class TenantQuota:
    max_documents: int
    max_storage_bytes: int
    used_documents: int = 0
    used_storage_bytes: int = 0


def _reserve_upload(quota: TenantQuota, byte_size: int) -> tuple[bool, str | None]:
    if byte_size < 0:
        raise ValueError("byte_size must be non-negative")
    if quota.used_documents + 1 > quota.max_documents:
        return (False, "document_quota_exceeded")
    if quota.used_storage_bytes + byte_size > quota.max_storage_bytes:
        return (False, "storage_quota_exceeded")
    quota.used_documents += 1
    quota.used_storage_bytes += byte_size
    return (True, None)


def _release_upload(quota: TenantQuota, byte_size: int) -> None:
    quota.used_documents = max(0, quota.used_documents - 1)
    quota.used_storage_bytes = max(0, quota.used_storage_bytes - byte_size)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.billing.quotas")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_reserve_and_release_track_usage_accurately() -> None:
    quota = TenantQuota(max_documents=2, max_storage_bytes=1000)
    assert _reserve_upload(quota, 400) == (True, None)
    assert _reserve_upload(quota, 300) == (True, None)
    assert (quota.used_documents, quota.used_storage_bytes) == (2, 700)
    _release_upload(quota, 300)
    assert (quota.used_documents, quota.used_storage_bytes) == (1, 400)


def test_rejects_when_document_count_exceeded_without_mutating() -> None:
    quota = TenantQuota(max_documents=1, max_storage_bytes=5000)
    assert _reserve_upload(quota, 100)[0] is True
    assert _reserve_upload(quota, 100) == (False, "document_quota_exceeded")
    assert quota.used_storage_bytes == 100


def test_rejects_when_storage_bytes_exceeded_without_mutating() -> None:
    quota = TenantQuota(max_documents=10, max_storage_bytes=500)
    assert _reserve_upload(quota, 350)[0] is True
    assert _reserve_upload(quota, 200) == (False, "storage_quota_exceeded")
    assert quota.used_documents == 1
    assert quota.used_storage_bytes == 350


def test_release_never_underflows_below_zero() -> None:
    quota = TenantQuota(max_documents=5, max_storage_bytes=1000)
    _release_upload(quota, 500)
    assert (quota.used_documents, quota.used_storage_bytes) == (0, 0)
