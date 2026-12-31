# DocuMind Security Runbook

## Controls

- **Hardened HTTP headers**: `RequestContextMiddleware` sets `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Strict-Transport-Security`.
- **Rate limiting**: Sliding-window per-client/workspace rate limiter returns HTTP `429` with `Retry-After`.
- **RBAC**: Workspace roles are strictly validated against `{owner, admin, editor, viewer}`.
- **Tamper-evident audit log**: Every mutation chains `SHA-256(prev_hash | workspace_id | action | resource | timestamp)` starting from 64 zero characters.
- **Container hardening**: Non-root runtime user, dropped Linux capabilities, and read-only root filesystem in Kubernetes.

## Audit Chain Integrity Incident

1. Query `GET /api/v1/admin/audit` and inspect `chain_valid` and `broken_index`.
2. Preserve immutable backups of the audit store before rotating credentials or restoring snapshots.
3. Correlate `X-Request-ID` across API gateway logs to identify the origin of unexpected mutations.
4. Rotate affected workspace tokens and file a post-incident review.
