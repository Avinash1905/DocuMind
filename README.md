# DocuMind

An AI-powered document understanding and knowledge workspace featuring multi-format ingestion, OCR & layout analysis, semantic chunking, hybrid BM25/vector search, grounded Q&A with citations, workspace collaboration, FastAPI backend, React console, and CI/CD.

## Module Layout

- `src/documind/core/` — config, exceptions, domain models, logging, telemetry, registry, resilience, cache, utils
- `src/documind/ingestion/` — local, URL, cloud storage, archive, email, dedup, validation & quarantine
- `src/documind/parsing/` — PDF, DOCX, XLSX/CSV, PPTX, HTML/MD, XML, OCR, layout & table extraction
- `src/documind/knowledge/` — chunking, embeddings, BM25, vector store, hybrid RRF, reranking, graph & facets
- `src/documind/qa/` — prompt registry, LLM adapter, citation grounding, synthesis, guardrails & eval
- `src/documind/security/` — auth, RBAC, PII redaction, hash-chained audit logs & retention
- `src/documind/api/` & `cli.py` — FastAPI app, schemas, REST/SSE routes, SDK client & CLI
- `frontend/` — TypeScript/React workspace console
- `tests/`, `infra/`, `.github/workflows/ci.yml`, `docs/`

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
