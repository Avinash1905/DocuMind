# DocuMind API Guide

Base URL: `http://127.0.0.1:8000`
API Prefix: `/api/v1`

## Common Headers

- `X-Request-ID`: Optional correlation ID echoed in every response.
- `X-Workspace-ID`: Target workspace identifier (defaults to `ws_default`).
- `Authorization`: `Bearer <token>` when authentication is enabled.

## System Endpoints

- `GET /health` — Liveness probe returning service status and version.
- `GET /ready` — Readiness probe returning document and workspace counts.

## Documents & Jobs

- `POST /api/v1/documents` — Upload text or base64 content with automatic SHA-256 deduplication.
- `GET /api/v1/documents?workspace_id=...` — List active documents in a workspace.
- `GET /api/v1/documents/{document_id}` — Fetch document metadata.
- `GET /api/v1/documents/{document_id}/content` — Fetch extracted document text.
- `DELETE /api/v1/documents/{document_id}` — Soft-delete a document and append an audit event.
- `GET /api/v1/jobs/{job_id}` — Retrieve ingestion job progress and stage.

## Hybrid Search & Grounded Q&A

- `POST /api/v1/search` — Execute `bm25`, `vector`, or `hybrid` search (`alpha` blends lexical vs. semantic scores).
- `POST /api/v1/qa` — Generate a grounded answer with `[cit_N]` citations. Set `"stream": true` for SSE frames (`token`, `citations`, `done`).

## Administration & Audit

- `GET /api/v1/admin/workspaces` — List workspaces.
- `PATCH /api/v1/admin/workspaces/{workspace_id}` — Update retention and upload limits.
- `POST /api/v1/admin/workspaces/{workspace_id}/members` — Upsert a member with role (`owner`, `admin`, `editor`, `viewer`).
- `GET /api/v1/admin/audit` — Query audit events and verify SHA-256 chain integrity (`chain_valid`, `broken_index`).
