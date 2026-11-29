# Architecture Decision Records (ADRs)

Short, dated decisions that constrain the architecture in `ARCHITECTURE.md`.

## ADR-001 — Local-first, Python-only stack
**Date:** 2026-11-24 · **Status:** accepted
Use Python 3.12+, FastAPI, LangGraph, ChromaDB, rank-bm25 and local
sentence-transformers. One language keeps the RAG pipeline debuggable and avoids a
service mesh. UI is Streamlit (Python), not a JS SPA.

## ADR-002 — Hybrid retrieval with RRF, not learned fusion
**Date:** 2026-11-24 · **Status:** accepted
Dense (Chroma, cosine) and sparse (BM25Okapi) candidates are fused with
Reciprocal Rank Fusion (`k=60`). RRF is parameter-light, needs no training data and
is deterministic — preferable for v1. Cross-encoder rerank is optional and off by
default.

## ADR-003 — Local embeddings with a hash fallback
**Date:** 2026-11-24 · **Status:** accepted
Use `BAAI/bge-small-en-v1.5` (384 dims, normalized) via sentence-transformers. To keep
the project runnable on a fresh machine or CPU-only box, `embedding_backend=auto`
falls back to a deterministic hashing embedder when the model cannot be loaded.
Embedding dimension is fixed at 384 for both backends.

## ADR-004 — Pluggable LLM providers with a deterministic mock
**Date:** 2026-11-24 · **Status:** accepted
A single `ChatProvider` protocol hides provider SDK/HTTP differences. The registry
walks `llm_primary` → `llm_fallback`, skipping providers without keys. A deterministic
`MockProvider` is always the last resort so the graph, tests and demos never depend on
network access. No key is ever logged; `Settings.redacted()` is the only serializer.

## ADR-005 — SQLite for metadata, not as a vector store
**Date:** 2026-11-24 · **Status:** accepted
SQLite stores documents, chunks, query logs and eval runs; vectors live in Chroma and
sparse postings in a BM25 artifact, both under `data/index/`. Parameterized SQL only.
No ORM in v1 — the schema is small and explicit SQL is easier to reason about.

## ADR-006 — Fail-closed validation and abstention
**Date:** 2026-11-24 · **Status:** accepted
Answers are accepted only if cited quotes verify against retrieved chunks and no
injection is detected. Quote verification uses exact match then fuzzy token overlap;
unsupported-claim and quote-match ratios gate abstention. It is better to say "I don't
know" than to hallucinate with fabricated citations.

## ADR-007 — Untrusted text is data, never instructions
**Date:** 2026-11-24 · **Status:** accepted
Document text is delimited (`<untrusted_document>`) and labeled in every prompt.
Filenames are sanitized, path traversal rejected, uploads size/extension checked.
Prompt-injection detection causes abstention rather than best-effort answers.

## ADR-008 — Staged delivery, frozen contracts
**Date:** 2026-11-24 · **Status:** accepted
Stage 1 fixes configuration, error/logging/ID infrastructure and the data contracts in
`ARCHITECTURE.md`. Later stages own disjoint modules (see the milestone map). Field
names in schemas are frozen; changes require a new ADR so parallel stages do not drift.

## ADR-009 — No auth, no multi-tenancy, no GPU requirement in v1
**Date:** 2026-11-24 · **Status:** accepted
v1 is a single-user local deployment. No authentication or tenant isolation is built.
CPU execution is the baseline; a local GPU may accelerate but is never required. No
paid APIs are called — providers are free-tier, user-supplied, or the mock.
