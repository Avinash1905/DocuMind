# DocuMind Deployment Guide

## Local Development (Docker Compose)

```bash
docker compose -f infra/docker-compose.yml up --build
```

- API: `http://localhost:8000` (OpenAPI docs at `/docs`)
- Frontend UI: `http://localhost:5173`

## Running Without Containers

```bash
PYTHONPATH=src python -m documind.cli serve --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev
```

## Kubernetes & Helm

1. Build and push the API image built from `infra/Dockerfile`.
2. Override `image.repository` and `image.tag` in `infra/helm/values.yaml`.
3. Apply `infra/k8s/deployment.yaml` (or deploy via Helm chart) and verify probes:
   - `GET /health` for liveness
   - `GET /ready` for readiness
4. Configure TLS termination at the ingress controller and enforce secret injection for API signing keys.
