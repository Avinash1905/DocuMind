"""Shared pytest fixtures for the DocuMind test suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import pytest

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if SRC_ROOT.is_dir() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


@pytest.fixture
def sample_documents() -> Dict[str, str]:
    """Representative corpus spanning policy, architecture, and finance text."""
    return {
        "security_policy.md": (
            "All workspace documents must be encrypted at rest with AES-256-GCM. "
            "Audit logs maintain a SHA-256 hash chain for tamper detection. "
            "PII such as emails and SSNs must be redacted before external LLM calls."
        ),
        "architecture.md": (
            "DocuMind combines BM25 lexical retrieval with dense vector similarity "
            "using reciprocal rank fusion in its hybrid search engine."
        ),
        "q4_notes.txt": (
            "Annual revenue reached 42 million dollars with 99.95 percent API uptime. "
            "Customer retention stayed above 94 percent across enterprise workspaces."
        ),
    }


@pytest.fixture
def temp_workspace_dir(tmp_path: Path, sample_documents: Dict[str, str]) -> Path:
    """Materialize sample documents in a temporary directory."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    for name, body in sample_documents.items():
        (ws_dir / name).write_text(body, encoding="utf-8")
    return ws_dir
