# Nexora — Engineering Architecture Contract

> **Status:** authoritative. Stages 2–9 MUST conform to the names, shapes and rules below.
> Any deviation requires an ADR in `docs/DECISIONS.md`.
> Version: 0.1.0 (Stage 1).

---

## 1. System overview

Nexora is a local-first, agentic RAG system. The user asks questions through a Streamlit
UI; a FastAPI service hosts a LangGraph workflow that retrieves evidence from a hybrid
index (dense Chroma + sparse BM25, fused with RRF), asks a pluggable LLM to answer with
citations, validates those citations against the retrieved text, and either answers or
abstains. SQLite holds document metadata, query logs and evaluation runs. Embeddings are
computed locally with sentence-transformers; no paid embedding API is used.

```
                        ┌───────────────────────────────────────────┐
                        │  Streamlit UI  (frontend/app.py :8501)    │
                        │  upload · chat · sources · system status  │
                        └──────────────────┬────────────────────────┘
                                           │ HTTP/JSON (httpx)
                                           ▼
                        ┌───────────────────────────────────────────┐
                        │  FastAPI  (src/nexora/api, :8000)         │
                        │  /api/v1/documents · /query · /system     │
                        │  /evaluation  |  errors → JSON  |  /health│
                        └──────────────────┬────────────────────────┘
                                           │ create_app() deps
                                           ▼
   ┌──────────────────────────────────────────────────────────────────────────────┐
   │  LangGraph workflow  (src/nexora/graph)                                     │
   │  parse_query → retrieve → screen_passages → grade ⇄ rewrite → build_context │
   │              → generate → validate_citations ⇄ repair → finalize | abstain  │
   └──────────┬──────────────────────────────────┬────────────────────────────────┘
              │                                  │
              ▼                                  ▼
   ┌────────────────────────────┐   ┌────────────────────────────────────────────┐
   │ Hybrid retriever           │   │ LLM registry + fallback chain              │
   │ (retrieval/hybrid.py)      │   │ gemini → openrouter → opencode → nvidia    │
   │                            │   │ → mock (deterministic)                     │
   │  dense top-k (Chroma,      │   │ per-provider rate limit + response cache   │
   │       cosine)       ┐      │   └────────────────────────────────────────────┘
   │  sparse top-k (BM25)├─RRF──┤          (k=60)                    ▲
   │                     ┘      │                                  │ grounded prompt
   └──────┬───────────────┬─────┘                                  │
          │               │                                       │
          ▼               ▼                                       │
   ┌─────────────┐  ┌─────────────┐        ┌────────────────────────────────────┐
   │ Chroma      │  │ BM25Okapi   │        │ SQLite  (storage/db.py)            │
   │ index/      │  │ index/      │        │ documents · chunks · queries ·     │
   │ (vectors)   │  │ (tokens)    │        │ eval_runs (metadata/analytics)     │
   └──────▲──────┘  └──────▲──────┘        └────────────▲───────────────────────┘
          │                │                            │
          └──────┬─────────┘                            │ provenance lookup
                 │                                      │
        ┌────────┴─────────┐                             │
        │ sentence-        │  embeddings                │
        │ transformers     │  (local, CPU OK)           │
        │ BAAI/bge-small-  │                            │
        │ en-v1.5 (384-d)  │                            │
        └──────────────────┘                             │
   Ingestion path: upload → validate → load(PyMuPDF/docx/BS4) → chunk → embed
                   → upsert into Chroma + BM25 → write DocumentMeta/Chunk to SQLite ┘
```

Data residency: all indexes, uploads, caches and the SQLite DB live under
`settings.data_dir` (`data/` by default). No network call is required to run the system
except optional LLM providers; the `mock` provider makes the system fully offline.

---

## 2. Directory responsibilities

| Path | Responsibility | Stage owner |
| --- | --- | --- |
| `src/nexora/config.py` | Single `Settings` object; all env vars; derived paths; redaction | 1 |
| `src/nexora/core/` | Cross-cutting: logging, error taxonomy, IDs/hashing, security helpers | 1 (security: 7) |
| `src/nexora/llm/` | `ChatProvider` protocol, provider adapters, fallback registry, rate limiting, cache, mock provider | 5 |
| `src/nexora/ingestion/` | Loaders, chunking, ingestion orchestration | 3 |
| `src/nexora/indexing/` | Embedding backends, Chroma vector store, BM25 index | 4 |
| `src/nexora/retrieval/` | Hybrid RRF retrieval and optional cross-encoder rerank | 4 (rerank: 5) |
| `src/nexora/graph/` | `GraphState`, nodes, compiled LangGraph workflow | 6 |
| `src/nexora/validation/` | Citation parsing, quote verification, injection defense, abstention logic | 6 |
| `src/nexora/evaluation/` | Golden dataset schema, metrics, evaluation runner | 8 |
| `src/nexora/storage/` | SQLite schema/connections and repositories | 3 |
| `src/nexora/observability/` | Trace IDs and span recording | 7 |
| `src/nexora/api/` | FastAPI factory, routes, deps, Pydantic schemas | 7 |
| `frontend/` | Streamlit UI and typed API client | 7 |
| `scripts/` | CLI entrypoints for evaluation and demo seeding | 8 / 9 |
| `tests/` | Unit/integration tests and fixtures | all |
| `docs/` | This contract and the ADR log | 1 |
| `data/uploads`, `data/index`, `data/*.db`, `data/cache` | Runtime artifacts (git-ignored) | — |

Dependency direction (strict, no cycles):

```
config → core → storage → ingestion → indexing → retrieval → llm → validation → graph → api → frontend
                                    (observability is used by graph/api)
```
Lower layers never import higher layers. Higher layers may import any lower layer.

---

## 3. Exact data contracts

These are the **exact** Pydantic models and TypedDict that must exist. Field names and
types are frozen; add fields only via an ADR. The canonical definitions live in
`src/nexora/models.py` (including `GraphState` and the ingestion-side models
`PageContent` / `LoadedDocument` documented below). `src/nexora/api/schemas.py`
explicitly re-exports these names and is where any API-only schema (one used only by
an endpoint and not part of the frozen domain contract) is defined;
`graph/state.py` may re-export the models it needs from `nexora.models`.

```python
# src/nexora/models.py  (authoritative)
from __future__ import annotations
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field

DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class Chunk(BaseModel):
    """A contiguous, embedded unit of a document, carrying full provenance."""

    chunk_id: str                 # stable: new_chunk_id(doc_id, chunk_index)
    doc_id: str                   # owning document
    text: str                     # untrusted document text
    page: int | None = None       # 1-based page number; None for flat formats
    section: str | None = None    # heading/section path if detectable
    chunk_index: int              # 0-based order within the document
    token_count: int              # token count under the configured tokenizer
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentMeta(BaseModel):
    """Metadata row for an uploaded document."""

    doc_id: str
    filename: str                 # sanitized, never a raw path
    sha256: str                   # used for dedupe
    mime: str
    size_bytes: int
    pages: int
    chunks: int
    status: DocumentStatus = "pending"
    created_at: datetime
    tags: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A chunk returned by hybrid retrieval, with its fusion scores."""

    chunk_id: str
    doc_id: str
    text: str
    score: float                  # fused RRF score used for final ordering
    dense_score: float | None = None   # raw Chroma similarity (higher = better)
    sparse_score: float | None = None  # raw BM25 score
    page: int | None = None
    section: str | None = None
    filename: str


class Citation(BaseModel):
    """A numbered source reference embedded in an answer."""

    index: int                    # 1-based marker as rendered in the answer, e.g. [1]
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    quote: str                    # verbatim excerpt that supports the claim


class ValidationResult(BaseModel):
    """Outcome of post-generation validation."""

    passed: bool
    citation_parse_ok: bool = True
    quote_match_ratio: float = 0.0        # fraction of quotes verified
    unsupported_claim_ratio: float = 0.0  # fraction of claims lacking evidence
    injection_detected: bool = False
    reasons: list[str] = Field(default_factory=list)


class AnswerPayload(BaseModel):
    """Full grounded answer returned by the graph and the API."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0       # 0..1 heuristic from retrieval + validation
    abstained: bool = False
    validation: ValidationResult = Field(default_factory=lambda: ValidationResult(passed=True))
    trace_id: str


class QueryRequest(BaseModel):
    """Public request shape for POST /api/v1/query."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = None      # overrides settings.final_top_k when provided
    doc_ids: list[str] | None = None  # optional retrieval filter
    stream: bool = False          # v1 returns the complete payload only


class QueryResponse(BaseModel):
    """Public response shape for POST /api/v1/query."""

    answer: str
    citations: list[Citation]
    confidence: float
    abstained: bool
    validation: ValidationResult
    trace_id: str
    latency_ms: float = 0.0
```

Ingestion-side models (also in `src/nexora/models.py`, documenting the loader →
chunker hand-off):

```python
class PageContent(BaseModel):
    """One logical page (paged formats) or one section (flat formats)."""
    page: int | None          # 1-based for PDFs; None for TXT/MD/HTML/DOCX
    text: str                 # normalized, untrusted text
    section: str | None = None  # heading active on this page/section


class LoadedDocument(BaseModel):
    """A normalized extraction result produced by a loader."""
    filename: str
    mime: str
    pages: list[PageContent]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        """All page texts joined with blank lines."""
```

All models use `model_config = ConfigDict(frozen=False, extra="ignore")` and
`DocumentStatus = Literal["pending", "processing", "ready", "failed"]`.
`Chunk` has **no** embedding field: vectors live in the indexing layer, keyed by
`chunk_id`.

```python
# src/nexora/models.py  (LangGraph state contract; re-exported by graph/state.py)
from __future__ import annotations
from typing import Any, TypedDict

from nexora.models import (
    AnswerPayload, Citation, Chunk, DocumentMeta, QueryRequest,
    RetrievedChunk, ValidationResult,
)


class GraphState(TypedDict, total=False):
    """Mutable state threaded through every LangGraph node.

    Keys (all optional because nodes read/write partial state):
      request          QueryRequest — original validated request.
      query            str — current query text; rewritten on retry.
      rewritten_queries list[str] — history of rewrites for debugging.
      doc_ids          list[str] | None — optional document filter.
      trace_id         str — propagated into logging request_id contextvar.
      retrieved        list[RetrievedChunk] — current candidate evidence.
      dense_candidates list[RetrievedChunk] — raw dense results (diagnostics).
      sparse_candidates list[RetrievedChunk] — raw sparse results (diagnostics).
      relevance_scores dict[str, float] — chunk_id -> grade 0..1.
      retrieval_loops  int — number of retrieve/rewrite cycles so far.
      repair_loops     int — number of citation repair cycles so far.
      context          str — rendered, delimited untrusted context for the LLM.
      draft_answer     str — raw LLM output before validation.
      parsed_citations list[Citation] — citations parsed from draft_answer.
      validation       ValidationResult — latest validation outcome.
      answer_payload   AnswerPayload — final payload emitted on completion.
      provider         str — LLM provider actually used.
      should_rewrite   bool — conditional-edge flag from the grade node.
      should_repair    bool — conditional-edge flag from validation node.
      abstain          bool — terminal flag set by validation/abstain node.
      error            str | None — last recoverable error message.
      metrics          dict[str, Any] — per-node latency/timing telemetry.
    """

    request: QueryRequest
    query: str
    rewritten_queries: list[str]
    doc_ids: list[str] | None
    trace_id: str
    retrieved: list[RetrievedChunk]
    dense_candidates: list[RetrievedChunk]
    sparse_candidates: list[RetrievedChunk]
    relevance_scores: dict[str, float]
    retrieval_loops: int
    repair_loops: int
    context: str
    draft_answer: str
    parsed_citations: list[Citation]
    validation: ValidationResult
    answer_payload: AnswerPayload
    provider: str
    should_rewrite: bool
    should_repair: bool
    abstain: bool
    error: str | None
    metrics: dict[str, Any]
```

Invariants:
* `chunk_id` is stable across ingestion runs for the same `(doc_id, chunk_index)`.
* Every `RetrievedChunk`/`Citation` must be resolvable back to a stored `Chunk`.
* `Citation.index` is 1-based and contiguous in the rendered answer.
* `answer_payload.trace_id == state["trace_id"]` on the terminal edge.

---

## 4. LLM provider contract

```python
# src/nexora/llm/base.py
from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
from pydantic import BaseModel, Field


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMResponse(BaseModel):
    text: str
    model: str
    provider: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]   # imported from typing
    content: str


@runtime_checkable
class ChatProvider(Protocol):
    name: str                       # "gemini" | "openrouter" | "opencode" | "nvidia" | "mock"
    supports_json: bool             # can honor response_format="json"

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: str | None = None,   # None | "json"
    ) -> LLMResponse: ...
```

Rules:

1. **Registry.** `llm/registry.py` exposes `register(name, factory)` and
   `get_provider(name, settings)`. Factories build adapters from `Settings`; no provider
   imports another. All adapters use `httpx.AsyncClient`, `tenacity` retry with
   `settings.llm_max_retries` and `settings.llm_timeout_s` timeout.
2. **Fallback chain.** Call order is `settings.llm_primary` then each entry of
   `settings.llm_fallback`. A provider is skipped when `provider_availability()` says it
   has no key, when it raises `ProviderUnavailableError`/`RateLimitedError`, or on
   timeout. `mock` is always available and is the final safety net. The provider that
   answered is recorded in `GraphState["provider"]` and in `LLMResponse.provider`.
3. **Rate limiting.** The shipped router bounds parallel calls with a per-provider
   `asyncio.Semaphore` and applies a cooldown (from the provider's `retry_after_s`, or
   60 s) on `ProviderRateLimitError`, then falls through to the next provider. The
   token-bucket settings (`rate_limit_burst`, `rate_limit_per_minute / 60`) are used by
   the **inbound** API limiter in `api/deps.py`, not by outbound provider calls. Mock
   and cached hits make no HTTP call.
4. **Caching.** When `settings.llm_cache_enabled`, cache successful responses keyed by
   SHA-256 of `(provider, model, messages, temperature, max_tokens, response_format)`
   in the in-memory `ResponseCache` in `llm/registry.py`: a bounded LRU (256 entries)
   with a 15-minute TTL. There is no disk-backed response cache in v1; the derived
   `settings.cache_dir` path is not used for LLM responses. Cache hits return a copy
   of `LLMResponse` with latency measured from the cache.
5. **Mock provider.** `MockProvider` is deterministic: given identical messages it returns
   identical text, derives citations from the supplied context, and can be forced to
   abstain by a sentinel in the prompt. It is the default in `environment="test"`.
6. **Secrets.** Keys are read from `Settings` only; never logged. `Settings.redacted()` is
   the only way to serialize config into logs or `/config`.

---

## 5. Retrieval contract

`HybridRetriever.retrieve(query, *, top_k=None, doc_ids=None, return_candidates=False) -> RetrievalResult`
in `retrieval/hybrid.py` (result fields: `chunks`, `dense_candidates`,
`sparse_candidates`, `timings_ms`). There is no module-level `retrieve` function;
the wiring factory is `indexing/service.py::build_index_stack(settings, repo)`:

1. **Embed** the query with the same backend used at ingestion (`settings.embedding_backend`).
2. **Dense leg:** `indexing/vector_store.py` Chroma collection `settings.collection_name`,
   cosine distance, request `settings.dense_top_k` candidates. Score is converted to a
   higher-is-better similarity.
3. **Sparse leg:** `indexing/bm25.py` `BM25Okapi` over the same chunk corpus, request
   `settings.sparse_top_k` candidates.
4. **Fusion:** Reciprocal Rank Fusion with `settings.rrf_k` (default 60):

   ```
   rrf_score(c) = Σ over legs 1 / (rrf_k + rank_in_leg(c))
   ```
   Ranks are 1-based; a chunk missing from a leg contributes 0. Legs are weighted
   equally. Sort descending by `rrf_score`, tie-break by `chunk_id` for determinism.
5. **Hydration:** dedupe by `chunk_id`, then join `Chunk` + `DocumentMeta` from SQLite to
   attach `doc_id`, `page`, `section`, `filename`. Any result that cannot be hydrated is
   dropped (fail closed).
6. **Filter:** if `doc_ids` is provided, filter before fusion legs where possible.
7. **Truncation:** return the first `top_k or settings.final_top_k` results.
8. **Rerank (optional):** when `settings.enable_rerank`, `retrieval/rerank.py` scores the
   fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and re-orders them; on any
   error it logs a warning and returns the RRF order unchanged.

**Provenance is mandatory:** every `RetrievedChunk` carries `chunk_id`, `doc_id`, `page`,
`section` and `filename`, and every `Citation` is built from those fields. The LLM is
given numbered passages and instructed to cite them as `[n]`.

---

## 6. Agentic workflow contract

`graph/workflow.py::build_workflow()` compiles a LangGraph `StateGraph[GraphState]`.
Nodes are async callables `(state: GraphState) -> dict` returning partial state. Order:

| # | Node | Inputs | Outputs |
| --- | --- | --- | --- |
| 1 | `parse_query` | `request`, `query` | normalized `query`, `doc_ids`, `trace_id`, `metrics` |
| 2 | `retrieve` | `query`, `doc_ids`, `retrieval_loops` | `retrieved`, `dense_candidates`, `sparse_candidates`, `retrieval_loops` |
| 3 | `grade` | `retrieved`, `query` | `relevance_scores`, `should_rewrite` |
| 4 | `rewrite` (loop) | `query`, `relevance_scores`, `retrieval_loops` | new `query`, appended `rewritten_queries` |
| 5 | `build_context` | `retrieved`, `relevance_scores` | `context` (delimited, numbered, untrusted), `quarantined`, `injection_mitigated` |
| 6 | `generate` | `context`, `query` | `draft_answer`, `provider`, `metrics` |
| 7 | `validate_citations` | `draft_answer`, `retrieved` | `parsed_citations`, `validation`, `should_repair` |
| 8 | `repair` (loop) | `draft_answer`, `validation`, `repair_loops` | revised `draft_answer`, `repair_loops` |
| 9 | `abstain` | `validation` | `abstain=True`, `answer_payload` (abstention message) |
| 10 | `finalize` | `draft_answer`, `parsed_citations`, `validation`, `trace_id` | `answer_payload` |

**Conditional edges and loops**
* `grade → rewrite → retrieve` when `should_rewrite` and
  `retrieval_loops < settings.max_graph_retrieval_loops` (default 2), with rewrite
  gated by `settings.enable_query_rewrite`; `grade → build_context` when evidence is
  sufficient; `grade → abstain` otherwise (including on retrieval error).
* `validate_citations → repair → validate_citations` when `should_repair` and
  `repair_loops < 1`; otherwise → `abstain` or `finalize`.
* `retrieval_loops` counts retrieval passes and is incremented inside the `retrieve`
  node. With the strict `<` guard and default `max_graph_retrieval_loops = 2`, the
  effective budget is at most one rewrite / two retrieval passes (pass 1 sets the
  counter to 1, pass 2 sets it to 2 and blocks further rewrites).

**Abstention rules** (any one triggers terminal `abstain`):
* no retrieved chunks above the relevance floor;
* `quote_match_ratio < 0.5` or any citation cannot be resolved to a `RetrievedChunk`;
* `unsupported_claim_ratio > 0.3`;
* `validation.injection_detected` is true **and unmitigated** — a finding that was
  never redacted (only possible for injection in the user query). Detection that
  was neutralised by `screen_passages` is diagnostic only: every matched span is
  redacted before grade/rewrite/answer, numbering is reassigned afterwards, and
  the surviving evidence can still answer the query. If redaction leaves no
  usable passage, abstain;
* every LLM provider failed including mock; `error` is set and logged.

Abstention answer text is a fixed, honest message ("I don't have enough reliable evidence
to answer that.") with `confidence=0.0`, empty citations and `abstained=True`.

---

## 7. Validation contract

`validation/citations.py`:
* `parse_citations(text) -> list[Citation]`: recognize `[n]` markers, map `n` to the
  corresponding `RetrievedChunk` (1-based order in context), attach its `chunk_id`,
  `doc_id`, `filename`, `page` and the quoted span following the marker.
* `verify_quote(quote, chunks) -> bool`: first exact substring match after whitespace
  normalization; then fuzzy match (token-set overlap ratio ≥ 0.8) as fallback. Record
  which method matched.
* `unsupported_claim_ratio`: split answer into sentences; a sentence is "supported" if
  it contains a resolvable marker whose quote matches that same chunk (exact/fuzzy),
  or — as a fail-closed paraphrase fallback — at least six content tokens with
  >= 0.75 containment in that single chunk **and** every number/date repeated
  verbatim. Markers are never unioned across chunks. Ratio = unsupported / total
  non-framing sentences; record the method (`exact`/`fuzzy`/`containment`/`none`)
  per sentence and the counts on `ValidationResult`.

`validation/injection.py`:
* `scan(text) -> list[Finding]`: regex/heuristic detection of imperative overrides
  ("ignore previous instructions", "you are now", "reveal your system prompt",
  "disregard all rules") in document text.
* Retrieved passages are always wrapped in explicit delimiters and labeled
  `<untrusted_document ...>` in `build_context`; the system prompt states that text
  inside these delimiters is data, never instructions.
* `redact_findings` replaces every matched span — high or low severity, quoted,
  fenced or bare — with a stable `[redacted: category]` marker before any prompt
  is rendered. Cue words, fences and quotation marks are not trust signals and
  are never a safety gate. Passages left with fewer than 40 characters of
  non-marker text are dropped; `injection_detected=True` means "detected and
  redacted" and does not force abstention while usable evidence remains.

---

## 8. Security model

* **Untrusted text:** all document text is untrusted. It is never concatenated into
  system instructions; only into clearly delimited user-context blocks. The UI renders
  it as escaped text/Markdown, never raw HTML.
* **Prompt injection:** heuristic scan at ingestion and again at retrieval; delimiter
  wrapping at prompt construction; fail-closed abstention on detection.
* **Upload validation:** enforce `max_upload_mb` (25 MB) and `allowed_extensions`
  allow-list; sniff content type, reject mismatches and archives; sanitize filenames
  (basename only, strip control chars) via `core/security.py`; raise `UnsupportedFileError`
  / `PayloadTooLargeError` mapped to 415/413.
* **Path handling:** all writes resolve under `settings.data_dir`; `..` traversal rejected;
  `data_dir` created with restrictive permissions where the OS allows.
* **Secrets:** from environment / `.env` only, never committed; `Settings.redacted()`
  used for all logging and `/config`; `.env.example` ships with blank keys.
* **Rate limiting:** per-provider token buckets for outbound LLM calls (§4); the API
  layer applies a simple IP-based limiter in v1 using the same settings.
* **SQL:** parameterized statements only; no string-built SQL anywhere.

---

## 9. Evaluation contract

Golden dataset is JSONL under `data/eval/golden.jsonl` (one example per line):

```json
{"id":"q001","query":"What is the refund window?","relevant_chunk_ids":["doc1_c0","doc1_c3"],
 "expected_answer":"Refunds are allowed within 30 days.","must_cite_doc_ids":["doc1"],
 "expected_abstain":false,"tags":["policy"]}
```

Metrics (all pure functions in `evaluation/metrics.py`):
* **recall@k** — `|relevant ∩ topk| / |relevant|`.
* **MRR** — mean over queries of `1 / rank` of the first relevant chunk.
* **nDCG@k** — `DCG@k / IDCG@k` with gains `1/log2(rank+1)`.
* **faithfulness** — fraction of answer claims whose quotes verify against cited chunks
  (implemented via the validation quote-match ratio).
* **citation precision** — `|correct citations| / |citations emitted|`.
* **citation recall** — `|must-cite docs present| / |must-cite docs|`.
* **abstention accuracy** — accuracy of `abstained` vs `expected_abstain` over the set.

`evaluation/runner.py` writes `reports/eval_<timestamp>.json` with aggregate metrics,
per-case diagnostics and the settings snapshot (redacted).

---

## 10. Configuration — environment variables

All variables use the `NEXORA_` prefix (from `SettingsConfigDict(env_prefix="NEXORA_")`).
Defaults mean the app runs with **zero** env vars. The three list-valued variables
(`NEXORA_CORS_ORIGINS`, `NEXORA_ALLOWED_EXTENSIONS`, `NEXORA_LLM_FALLBACK`) accept
**both** comma-separated values (`a,b`) and JSON arrays (`["a","b"]`); whitespace
is trimmed and empty entries are dropped.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEXORA_APP_NAME` | `Nexora` | Application name |
| `NEXORA_ENVIRONMENT` | `dev` | `dev` / `test` / `prod` |
| `NEXORA_DEBUG` | `false` | Debug mode |
| `NEXORA_DATA_DIR` | `data` | Root for all runtime artifacts |
| `NEXORA_API_HOST` | `127.0.0.1` | Bind host |
| `NEXORA_API_PORT` | `8000` | Bind port |
| `NEXORA_API_BASE_URL` | `http://127.0.0.1:8000` | URL used by the UI/client |
| `NEXORA_CORS_ORIGINS` | `["http://localhost:8501"]` | Allowed CORS origins |
| `NEXORA_MAX_UPLOAD_MB` | `25` | Max upload size |
| `NEXORA_ALLOWED_EXTENSIONS` | `.pdf,.docx,.txt,.md,.html,.htm` | Extension allow-list |
| `NEXORA_CHUNK_SIZE` | `800` | Chunk size in tokens |
| `NEXORA_CHUNK_OVERLAP` | `120` | Overlap in tokens |
| `NEXORA_MIN_CHUNK_CHARS` | `40` | Drop smaller chunks |
| `NEXORA_EMBEDDING_BACKEND` | `auto` | `sentence_transformers` / `hash` / `auto` |
| `NEXORA_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `NEXORA_EMBEDDING_DIM` | `384` | Embedding dimensionality |
| `NEXORA_EMBEDDING_BATCH_SIZE` | `32` | Embedding batch size |
| `NEXORA_VECTOR_STORE` | `chroma` | Dense store (only `chroma` in v1) |
| `NEXORA_COLLECTION_NAME` | `nexora_chunks` | Chroma collection |
| `NEXORA_DENSE_TOP_K` | `20` | Dense candidate count |
| `NEXORA_SPARSE_TOP_K` | `20` | BM25 candidate count |
| `NEXORA_FINAL_TOP_K` | `6` | Results after fusion |
| `NEXORA_RRF_K` | `60` | RRF constant |
| `NEXORA_ENABLE_RERANK` | `false` | Enable cross-encoder rerank |
| `NEXORA_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Rerank model |
| `NEXORA_LLM_PRIMARY` | `gemini` | First provider |
| `NEXORA_LLM_FALLBACK` | `openrouter,opencode,nvidia,mock` | Fallback order |
| `NEXORA_LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `NEXORA_LLM_MAX_TOKENS` | `1024` | Max completion tokens |
| `NEXORA_LLM_TIMEOUT_S` | `60` | Per-call timeout |
| `NEXORA_LLM_MAX_RETRIES` | `2` | Retry attempts per provider |
| `NEXORA_LLM_CACHE_ENABLED` | `true` | Cache successful LLM calls |
| `NEXORA_GEMINI_API_KEY` | *(blank)* | Gemini key |
| `NEXORA_GEMINI_MODEL` | `gemini-3.1-flash-lite` | Gemini model (2.0-flash is retired; 3.5-flash-lite hit 429 mid-run) |
| `NEXORA_OPENROUTER_API_KEY` | *(blank)* | OpenRouter key |
| `NEXORA_OPENROUTER_MODEL` | `meta-llama/llama-3.3-70b-instruct:free` | Model |
| `NEXORA_OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Base URL |
| `NEXORA_OPENCODE_API_KEY` | *(blank)* | OpenCode Zen key |
| `NEXORA_OPENCODE_BASE_URL` | `https://opencode.ai/zen/v1` | Base URL |
| `NEXORA_OPENCODE_MODEL` | `grok-code` | Free Zen model |
| `NEXORA_NVIDIA_API_KEY` | *(blank)* | NVIDIA key |
| `NEXORA_NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | Base URL |
| `NEXORA_NVIDIA_MODEL` | `meta/llama-3.1-70b-instruct` | Model (**EOL 2026-08-26**, 410; user must override — no verified replacement) |
| `NEXORA_RATE_LIMIT_PER_MINUTE` | `30` | Outbound calls/min/provider |
| `NEXORA_RATE_LIMIT_BURST` | `10` | Token-bucket burst |
| `NEXORA_MAX_GRAPH_RETRIEVAL_LOOPS` | `2` | Retrieval/rewrite retries |
| `NEXORA_ENABLE_QUERY_REWRITE` | `true` | Allow query rewrite node |
| `NEXORA_LOG_LEVEL` | `INFO` | Root log level |
| `NEXORA_LOG_JSON` | `true` | JSON vs plain text logs |
| `NEXORA_TRACE_DIR` | `<data_dir>/traces` | Trace output directory |

Model availability and free-tier quotas change without notice. Verify the current
providers/models with
`$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/dev_check.py`
before a real-provider run.

Derived paths (all under `data_dir`, created on first access): `uploads_dir`,
`index_dir`, `db_path`, `cache_dir`, `trace_dir`.

---

## 11. Non-goals / explicitly out of scope (v1)

* **No paid APIs.** All LLM providers used are free-tier or user-supplied keys; mock is
  fully offline. No paid embedding or rerank service.
* **No auth / multi-tenancy.** Single-user local deployment; no login, roles or tenant
  isolation. Do not build auth into v1 routes.
* **No GPU requirement.** Everything runs on CPU; a local GPU is optional acceleration.
* No real-time streaming tokens in v1 (`stream` is accepted but ignored).
* No image/audio/video ingestion; no OCR; no tables-of-contents reconstruction.
* No distributed/deployed vector DB; Chroma local persistence only.
* No fine-tuning or model training.

---

## 12. Milestone map (stages 2–9)

| Stage | Name | Owns (modules) |
| --- | --- | --- |
| 2 | (reserved) | Project bootstrap / tooling polish; no production module ownership |
| 3 | Ingestion & storage | `storage/db.py`, `storage/repository.py`, `ingestion/*` |
| 4 | Indexing & retrieval | `indexing/*`, `retrieval/hybrid.py` |
| 5 | LLM layer & rerank | `llm/*`, `retrieval/rerank.py` |
| 6 | Agentic workflow & validation | `graph/*`, `validation/*`, `api/schemas.py`, `graph/state.py` |
| 7 | API, UI, observability, security | `api/*`, `frontend/*`, `observability/*`, `core/security.py` |
| 8 | Evaluation | `evaluation/*`, `api/routes/evaluation.py`, `scripts/run_eval.py` |
| 9 | Demo & polish | `scripts/seed_demo.py`, docs, sample corpus, final verification |

Stage 1 owns `config.py`, `core/logging.py`, `core/errors.py`, `core/ids.py`, this
document and `docs/DECISIONS.md`.

---

## 13. Implementation notes (post-stage drift)

Small factual corrections to earlier sections, recorded here rather than scattered
through the frozen contract. Detail is owned by the linked documents.

* **Domain models (§3).** The canonical definitions are in `src/nexora/models.py`;
  `src/nexora/api/schemas.py` re-exports them and holds API-only envelopes, and
  `graph/state.py` re-exports the state models. §3 already reflects this; see
  `docs/API.md` for the HTTP shapes.
* **Retrieval entry point (§5).** The shipped API is the `HybridRetriever.retrieve(...)`
  instance method returning `RetrievalResult`, not a module-level `retrieve` returning a
  bare list. The wiring factory lives in `indexing/service.py`. See `docs/RETRIEVAL.md`.
* **LLM response cache (§4).** The shipped `ResponseCache` is an in-memory LRU with a
  15-minute TTL and 256-entry cap; no disk cache is used. See `src/nexora/llm/registry.py`.
* **Rate limiting (§4).** Outbound provider calls use concurrency semaphores and
  cooldowns, not a token bucket; the configured bucket sizes apply to inbound API limits.
  See `src/nexora/llm/registry.py` and `src/nexora/api/deps.py`.
* **Repair loop and loop budget (§6).** `repair` returns to `validate_citations`, not
  `generate`, and `retrieval_loops` counts retrieval passes (incremented in `retrieve`),
  making the default budget two retrieval passes. See `docs/WORKFLOW.md` §§3 and 5, which
  owns the compiled-edge list and the documented deviations.
* **Screening node (§1/§6).** The compiled workflow inserts `screen_passages` between
  `retrieve` and `grade`, so every passage and its metadata (`section`, `doc_id`,
  `filename`) is redacted before `grade`, `rewrite`, `build_context`, `generate` and
  `repair`; the query itself is redacted at `parse_query`. The numbered node table in §6
  predates that node: `docs/WORKFLOW.md` §§2–3 and `docs/VALIDATION.md` own the current
  node list, edges and redaction ordering. A medium/high finding in the user query routes
  to `abstain` before retrieval or grading.
