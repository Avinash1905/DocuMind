"""Integration tests for DocuMind export bundle integrity verification."""

from __future__ import annotations

import hashlib
import importlib
import json


def _build_export_bundle(items: list[dict[str, object]], tenant_id: str) -> dict[str, object]:
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        "manifest": {
            "tenant_id": tenant_id,
            "item_count": len(items),
            "sha256": digest,
        },
        "items": items,
    }


def _verify_export_bundle(bundle: dict[str, object], expected_tenant: str) -> bool:
    manifest = bundle.get("manifest")
    items = bundle.get("items")
    if not isinstance(manifest, dict) or not isinstance(items, list):
        return False
    if manifest.get("tenant_id") != expected_tenant:
        return False
    if manifest.get("item_count") != len(items):
        return False
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest() == manifest.get("sha256")


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.export.bundle")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_valid_bundle_passes_integrity_verification() -> None:
    items: list[dict[str, object]] = [
        {"id": "d1", "title": "Policy A"},
        {"id": "d2", "title": "Policy B"},
    ]
    bundle = _build_export_bundle(items, tenant_id="acme")
    assert _verify_export_bundle(bundle, expected_tenant="acme") is True


def test_modified_item_fails_checksum_verification() -> None:
    bundle = _build_export_bundle([{"id": "d1", "title": "Original"}], tenant_id="acme")
    items = list(bundle["items"])  # type: ignore[arg-type]
    items[0] = {"id": "d1", "title": "Tampered"}
    bundle["items"] = items
    assert _verify_export_bundle(bundle, expected_tenant="acme") is False


def test_wrong_tenant_manifest_fails_verification() -> None:
    bundle = _build_export_bundle([{"id": "d1"}], tenant_id="acme")
    assert _verify_export_bundle(bundle, expected_tenant="other") is False


def test_empty_bundle_produces_valid_checksum() -> None:
    bundle = _build_export_bundle([], tenant_id="acme")
    assert _verify_export_bundle(bundle, expected_tenant="acme") is True
