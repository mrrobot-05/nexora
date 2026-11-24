# Nexora

Agentic RAG & Document Intelligence Platform (Python · FastAPI · LangGraph ·
ChromaDB · BM25 · local embeddings · Streamlit).

> **Stage 1 scaffold.** Core configuration, logging, errors, IDs and the engineering
> contract are in place. RAG features are not implemented yet. See
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the authoritative contract and
> [docs/DECISIONS.md](docs/DECISIONS.md) for the ADR log.

## Quick start (Stage 1)

```bash
python -m pip install -e .            # or: pip install -r requirements.txt
make test                             # PYTHONPATH=src pytest
python -c "from nexora.config import get_settings; print(get_settings().redacted())"
```

`requirements.txt` and `requirements-dev.txt` mirror `pyproject.toml`; install with
`pip install -r requirements.txt` (add `-r requirements-dev.txt` for development).
`pyproject.toml` is the single source of truth for dependency versions.

All configuration is via `NEXORA_*` environment variables or a `.env` file — copy
`.env.example` to `.env` and fill in provider keys as needed. The system runs with
zero env vars using the deterministic mock provider.

The Streamlit UI is started with `make ui` and the API with `make dev`.
