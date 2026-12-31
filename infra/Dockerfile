# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml* README.md* ./
COPY src ./src

RUN pip install --upgrade pip && \
    if [ -f pyproject.toml ]; then pip wheel --wheel-dir /wheels ".[api]"; else pip wheel --wheel-dir /wheels fastapi uvicorn pydantic httpx; fi

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DOCUMIND_HOST=0.0.0.0 \
    DOCUMIND_PORT=8000

RUN groupadd --system documind && useradd --system --gid documind --create-home documind

WORKDIR /app
COPY --from=builder /wheels /wheels
COPY src ./src
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

USER documind
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "documind.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
