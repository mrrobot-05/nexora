# syntax=docker/dockerfile:1
# Single image that can run either the API (default CMD) or the Streamlit UI
# via a command override in docker-compose.yml.
#
# Base image is pinned by TAG, not by digest: no digest was resolvable when this
# file was authored, so none is invented here. Python 3.12 matches the pinned
# requirements (numpy, scipy and networkx require >=3.12) and is the version the
# torch wheels and the recorded results were produced on.
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# PyMuPDF ships manylinux wheels that bundle MuPDF; poppler is NOT needed and
# no apt packages are required at build time.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

# --- runtime ---------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/nexora/.cache/huggingface \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    NEXORA_DATA_DIR=/app/data \
    NEXORA_API_HOST=0.0.0.0

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin nexora \
    && mkdir -p /app/data /home/nexora/.cache/huggingface \
    && chown -R nexora:nexora /app /home/nexora

COPY --chown=nexora:nexora src/ ./src/
# .dockerignore keeps runtime artifacts (uploads, index, db, traces, reports)
# out of this layer; only the bundled sample corpus and golden set are copied.
COPY --chown=nexora:nexora data/ ./data/

# The sentence-transformers embedding model (BAAI/bge-small-en-v1.5, ~128 MB)
# is downloaded on first use into HF_HOME. To bake it into the image for fully
# offline deployments, uncomment the layer below while still running as root:
# RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
# For a purely offline deployment also set NEXORA_EMBEDDING_BACKEND=hash.

USER nexora

EXPOSE 8000

# urllib.request is in the standard library, so no curl package is installed.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "nexora.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
