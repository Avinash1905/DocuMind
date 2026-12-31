"""Command-line interface for DocuMind."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from documind.api.app import AppConfig, create_app
from documind.api.client import DocuMindClient

try:
    import uvicorn

    _HAS_UVICORN = True
except ImportError:  # pragma: no cover
    uvicorn = None  # type: ignore[assignment]
    _HAS_UVICORN = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="documind", description="DocuMind CLI for serving, ingesting, and querying.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="DocuMind API base URL")
    parser.add_argument("--workspace", default="ws_default", help="Target workspace ID")
    parser.add_argument("--api-key", default=None, help="Bearer token for API authentication")

    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the DocuMind HTTP API server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--debug", action="store_true")

    upload = subparsers.add_parser("upload", help="Upload a local text or markdown document")
    upload.add_argument("path", help="Path to the file to upload")
    upload.add_argument("--tag", dest="tags", action="append", default=[])

    search = subparsers.add_parser("search", help="Run hybrid search across the workspace")
    search.add_argument("query")
    search.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    search.add_argument("--top-k", type=int, default=5)

    ask = subparsers.add_parser("ask", help="Ask a grounded question with citations")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=6)

    subparsers.add_parser("health", help="Check API health status")
    return parser


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        if not _HAS_UVICORN:
            print("uvicorn is not installed. Install with `pip install 'documind[api]'`.", file=sys.stderr)
            return 2
        app = create_app(AppConfig(debug=args.debug))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    client = DocuMindClient(
        args.base_url,
        api_key=args.api_key,
        workspace_id=args.workspace,
    )

    if args.command == "health":
        _print_json(client.health())
        return 0

    if args.command == "upload":
        file_path = Path(args.path)
        if not file_path.is_file():
            print(f"File not found: {file_path}", file=sys.stderr)
            return 1
        text = file_path.read_text(encoding="utf-8")
        tags: List[str] = list(args.tags)
        _print_json(client.upload_text(file_path.name, text, tags=tags))
        return 0

    if args.command == "search":
        _print_json(client.search(args.query, mode=args.mode, top_k=args.top_k))
        return 0

    if args.command == "ask":
        _print_json(client.ask(args.question, top_k=args.top_k))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
