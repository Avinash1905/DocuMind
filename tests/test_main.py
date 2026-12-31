"""Smoke tests for top-level DocuMind package and CLI entrypoint."""

from __future__ import annotations

import pytest

from documind.cli import build_parser


def test_package_imports_cleanly() -> None:
    documind = pytest.importorskip("documind")
    assert documind is not None


def test_cli_parser_supports_core_subcommands() -> None:
    parser = build_parser()
    health_args = parser.parse_args(["health"])
    assert health_args.command == "health"

    search_args = parser.parse_args(["search", "encryption", "--mode", "hybrid", "--top-k", "3"])
    assert search_args.command == "search"
    assert search_args.query == "encryption"
    assert search_args.mode == "hybrid"
    assert search_args.top_k == 3

    ask_args = parser.parse_args(["ask", "What is the uptime SLA?"])
    assert ask_args.command == "ask"
    assert ask_args.question == "What is the uptime SLA?"


def test_cli_serve_defaults() -> None:
    parser = build_parser()
    serve_args = parser.parse_args(["serve"])
    assert serve_args.host == "127.0.0.1"
    assert serve_args.port == 8000
    assert serve_args.debug is False
