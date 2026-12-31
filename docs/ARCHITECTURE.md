# DocuMind Architecture

DocuMind is a modular enterprise document intelligence platform combining secure ingestion, structured parsing, hybrid retrieval, grounded Q&A with citations, and tamper-evident auditing.

## High-Level Flow

```text
Upload -> Deduplicate (SHA-256) -> Parse -> Chunk -> Index (BM25 + Vector)
                                                      |
Client -> FastAPI Middleware -> Hybrid Search / Q&A <-+
                  |
                  v
         SHA-256 Audit Chain
```

## Subsystems

| Layer | Package | Responsibility |
| --- | --- | --- |
| Core | `documind.core` | Configuration, structured logging, error types |
| Ingestion | `documind.ingestion` | Validation, SHA-256 deduplication, metadata capture |
| Parsing | `documind.parsing` | PDF, DOCX, spreadsheet, and markup extraction |
| Knowledge | `documind.knowledge` | Chunking, BM25 index, vector store, hybrid fusion |
| Q&A | `documind.qa` | Prompt assembly, citation grounding, guardrails, evals |
| Security | `documind.security` | Auth, RBAC, PII redaction, hash-chained audit logs |
| Workflows | `documind.workflows` | DAG runner, background queues, scheduled jobs |
| API & CLI | `documind.api`, `documind.cli` | FastAPI factory, schemas, routes, SDK client, CLI |
| UI | `frontend/` | React + TypeScript workspace for upload, search, Q&A, audit |

## Optional Dependency Strategy

Runtime extras (`fastapi`, `pydantic`, `httpx`, `uvicorn`) are guarded inside `documind.api` and `documind.cli` so the core library and pure-Python service functions remain importable and testable in minimal environments.
