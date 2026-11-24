# syntax=docker/dockerfile:1
# Multi-stage image for the Nexora FastAPI service.
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# --- runtime -------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    NEXORA_DATA_DIR=/app/data \
    NEXORA_API_HOST=0.0.0.0

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY src/ ./src/
COPY frontend/ ./frontend/

# The sentence-transformers embedding model (BAAI/bge-small-en-v1.5) is downloaded
# on first run into the mounted data/ volume (or the HF cache). Pre-bake it in a
# later stage with `sentence-transformers` once the index stage is implemented.
RUN mkdir -p /app/data && useradd --create-home --uid 10001 nexora \
    && chown -R nexora:nexora /app
USER nexora

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "nexora.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
