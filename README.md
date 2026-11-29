# Nexora — Agentic RAG & Document Intelligence Platform

Nexora is a local-first document question-answering service. It retrieves evidence from two incomparable scorers — local BGE dense vectors in Chroma and BM25 sparse tokens — and fuses their rankings with Reciprocal Rank Fusion instead of normalizing their scores. A LangGraph workflow grades the evidence, rewrites weak queries and retries retrieval, verifies every citation against the cited source chunk, repairs citation errors once, and abstains with a fixed message when the evidence does not support an answer. Instruction-like spans in the query, passage text and passage metadata are redacted before any model-visible prompt. It ships with a FastAPI service, a React SPA as the primary client, a legacy Streamlit UI and a 48-case golden set (see `data/eval/`); it runs offline with a deterministic hash embedding fallback and a mock LLM provider, and uses free-tier providers when keys are configured.

**Verified status:** `658 passed, 4 skipped` on the full test suite, verified on 2026-11-30; real-inference answer quality has **41/48** case coverage from a merged Gemini run (`wrong_fact = 0`, `under_abstention = 0`) — this is not a clean 48-case real evaluation.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009485?logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-workflow-1B365D) ![Chroma](https://img.shields.io/badge/Chroma-vector%20index-F1603E) ![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-legacy-FF4B4B?logo=streamlit&logoColor=white) ![tests](https://img.shields.io/badge/tests-658%20passed%2C%204%20skipped-brightgreen) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

All badges are static. A CI workflow is included at `.github/workflows/ci.yml` (ruff, mypy, pytest and the SPA typecheck/build); no dynamic status badge is embedded here.

## At a glance

| Layer | What is in the box |
| --- | --- |
| Stack | Python 3.12+, uv, GNU make, FastAPI, React 19, TypeScript, Vite, Tailwind, Streamlit |
| Retrieval | BGE `bge-small-en-v1.5` (384-d) dense + BM25 sparse, RRF `k=60`, 20+20 candidates → top 6; optional cross-encoder rerank (off by default) |
| Workflow | LangGraph: parse → retrieve → screen → grade ⇄ rewrite → generate → validate ⇄ repair → finalize / abstain |
| LLM | Gemini → OpenRouter → OpenCode → NVIDIA → deterministic mock; no paid APIs |
| Storage | SQLite is the source of truth; Chroma and BM25 are rebuildable; LLM response cache is in-memory only |
| UI | React SPA served by FastAPI on `:8000` (Vite dev server on `:5173`), Streamlit `:8501` as the legacy client |
| Verification | 658 tests passed / 4 skipped; 41/48 real-provider coverage; 48-case golden set (see `data/eval/`) |

## Contents

- [At a glance](#at-a-glance)
- [Contents](#contents)
- [Architecture](#architecture)
- [Retrieval pipeline](#retrieval-pipeline)
- [Agentic workflow](#agentic-workflow)
- [Measured results](#measured-results)
- [Demo and media](#demo-and-media)
- [Security and trust](#security-and-trust)
- [Tech stack](#tech-stack)
- [Quickstart](#quickstart)
- [Testing and evaluation](#testing-and-evaluation)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Architecture

End-to-end data flow. Screening/redaction runs **before** grading: `parse_query` redacts the query, and `screen_passages` redacts every passage immediately after retrieval, before `grade`, `rewrite` or any prompt is rendered.

```mermaid
flowchart LR
  subgraph Ingest
    SRC["PDF / DOCX / MD / HTML / TXT"] --> VAL["path safety + validation"] --> CH["token chunker: 800 / 120 overlap"]
  end
  subgraph Index
    EMB["BGE embeddings or hash fallback"] --> VEC[("Chroma vectors")]; TOK["BM25 tokens"] --> BM[("BM25 index")]; SQL[("SQLite: source of truth")]
  end
  subgraph Retrieve
    Q["query"] --> DEN["dense leg: top 20"] --> FUSE["RRF fusion: k=60"] --> RER["optional cross-encoder rerank"]; Q --> SPA["sparse leg: top 20"] --> FUSE
  end
  subgraph Reason
    PQ["parse_query: redact query"]; SCREEN["screen_passages: redact passages"] --> GRADE["grade"]
    GRADE -->|"weak"| RW["rewrite"]; GRADE -->|"sufficient"| CTX["build_context"] --> GEN["generate"] --> CHECK["validate_citations"]
    GRADE -->|"no evidence"| ABST["abstain"]; CHECK -->|"repair once"| REP["repair"] --> CHECK
    CHECK -->|"passed"| FIN["finalize"]; CHECK -->|"failed"| ABST
  end
  subgraph Serve
    RSPA["React SPA (served by FastAPI)"] --> API["FastAPI :8000"]
    S["Streamlit :8501 (legacy)"] --> API
  end
  API --> PQ --> Q; CH --> EMB; CH --> TOK; CH --> SQL
  VEC --> DEN; BM --> SPA; SQL --> FUSE; RER --> SCREEN
  GEN --> LLM["LLM router: gemini -> openrouter -> opencode -> nvidia -> mock"] --> GEN; FIN --> API; ABST --> API
```

Compiled LangGraph state machine (node names and edges from `docs/WORKFLOW.md` §3 and `src/nexora/graph/workflow.py`):

```mermaid
flowchart TD
  START((__start__)) --> PQ[parse_query]
  PQ -->|"query_blocked or error"| AB[abstain]; PQ -->|"otherwise"| RT[retrieve] --> SC[screen_passages] --> GR[grade]
  GR -->|"error"| AB; GR -->|"should_rewrite, loops left"| RW[rewrite] --> RT
  GR -->|"evidence_sufficient"| BC[build_context] --> GN[generate] --> VC[validate_citations]; GR -->|"otherwise"| AB
  VC -->|"unmitigated injection or error, no draft"| AB; VC -->|"should_repair, repair_loops < 1"| RP[repair] --> VC
  VC -->|"validation passed"| FI[finalize] --> END((__end__)); VC -->|"otherwise"| AB; AB --> END
```

**Request path.** *Ingest:* upload → filename/extension/content validation → loader (PyMuPDF, python-docx, BeautifulSoup or plain text) → token chunking → local embedding → upsert into Chroma and BM25 → `DocumentMeta` and `Chunk` rows in SQLite. *Query:* `POST /api/v1/query` → graph facade → parse/screen → retrieve → grade/rewrite → render delimited context → generate → validate → repair or abstain → finalize → `QueryResponse` plus a persisted trace. SQLite is the source of truth; Chroma and BM25 are rebuildable derived artifacts.

| Module (`src/nexora/…`) | Responsibility |
| --- | --- |
| `config.py`, `models.py`, `core/` | `Settings` from `NEXORA_*` env vars; frozen domain models and `GraphState`; logging, errors, IDs, security helpers |
| `ingestion/`, `storage/` | Loaders, token-aware chunker, `IngestionService`; SQLite schema, connections and repositories |
| `indexing/`, `retrieval/` | Embedding backends, Chroma store, BM25 index, `build_index_stack`; `HybridRetriever`, RRF, rerank |
| `llm/` | `ChatProvider` protocol, four free-tier adapters plus mock, registry, router, in-memory cache |
| `validation/` | Citation parsing/quote verification, injection scan, abstention policy and confidence |
| `graph/` | Node implementations, prompts, `GraphState` re-export, compiled workflow facade |
| `evaluation/` | Golden loader, pure metrics, async runner, ablation helpers |
| `observability/` | Trace IDs, monotonic spans, JSON trace persistence |
| `api/`, `frontend/` | FastAPI factory/routes/schemas; Streamlit app, typed HTTP client, formatting helpers |
| `web/` | React SPA source (`src/pages`, `src/components`, `src/api.ts`), Vite/Tailwind config; `dist/` is built, not committed |

All settings have defaults from `NEXORA_*` environment variables or a `.env` file, so the service starts with zero configuration (49 settings fields in the current build). Retrieval requests 20 dense and 20 sparse candidates, fuses them with RRF, and returns the first 6 hydrated chunks by default. If one retrieval leg raises, the other still answers and a warning is logged; only if both fail does the retriever raise `retrieval_failed`, and no chunks are ever fabricated. Each Chroma collection carries an embedding fingerprint: a mismatch (for example, switching from 384-d BGE to the hash backend) is detected at startup and the collection is rebuilt from SQLite rather than silently returning garbage neighbors. The authoritative contract is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Retrieval pipeline

```text
Chroma similarity   = 1 - cosine_distance, with cosine distance in [0, 2] -> similarity in [-1, 1]
BM25 score          = unbounded, often negative
RRF score(c)        = sum over legs of 1 / (60 + rank_in_leg(c))   # 1-based ranks; missing leg contributes 0
```

RRF was chosen over score normalization because the two legs are not comparable: cosine similarity is bounded while BM25 is not, and min-max or z-score calibration would make the ranking depend on whichever candidate is extreme in a given query. Ranks need no calibration, are deterministic, and tie-break by `chunk_id`; the cost is that score magnitude is discarded and a strong single-leg hit can be diluted. Hydration joins `Chunk` + `DocumentMeta` from SQLite before a result is returned, so unresolvable chunks are dropped rather than fabricated. An optional cross-encoder rerank reorders the fused candidates. Details: [docs/RETRIEVAL.md](docs/RETRIEVAL.md), ADR-002 in [docs/DECISIONS.md](docs/DECISIONS.md), and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Agentic workflow

| Node | Reads | Writes |
| --- | --- | --- |
| `parse_query` | `request` | normalized **redacted** `query`, `query_blocked`, `doc_ids`, `trace_id`, `rewritten_queries=[]`, `retrieval_loops=0`, `repair_loops=0`, `error`, `injection_detected`, `metrics` |
| `retrieve` | `query`, `doc_ids`, `request.top_k`, `retrieval_loops` | `retrieved`, `dense_candidates`, `sparse_candidates`, `retrieval_loops+1`, timings |
| `screen_passages` | `retrieved` | **redacted** `retrieved`, `quarantined`, `findings`, `redactions`, `injection_reasons`, `injection_detected`, `injection_mitigated`, optional `error` |
| `grade` | `retrieved` (redacted), `query`, `retrieval_loops` | `relevance_scores`, `should_rewrite`, advisory `evidence_sufficient`, best/strong counts |
| `rewrite` | `query`, `retrieved` (redacted), `relevance_scores`, `rewritten_queries` | reformulated `query`, appended `rewritten_queries` |
| `build_context` | `retrieved` (redacted) | numbered `context`, **budget-filtered** `retrieved`, optional `error` |
| `generate` | `query`, `context`, unmitigated injection/error | `draft_answer`, `provider`, `metrics["llm"]` |
| `validate_citations` | `draft_answer`, `retrieved`, injection flag | `parsed_citations`, `validation`, `should_repair`, verification ratios |
| `repair` | `query` (redacted), `draft_answer`, `context`, `validation.reasons`, `repair_loops` | revised `draft_answer`, `repair_loops+1`, `metrics["repair_llm"]` |
| `abstain` | `validation`, `error`, `trace_id` | `abstain=True`, fixed `answer_payload` |
| `finalize` | `draft_answer`, `parsed_citations`, `retrieved`, `validation`, `trace_id` | `answer_payload` with renumbered citations and confidence |

| From | Condition | To |
| --- | --- | --- |
| `parse_query` | `query_blocked` or `error` set | `abstain` |
| `parse_query` | otherwise | `retrieve` |
| `grade` | `error` set (retrieval failed) | `abstain` |
| `grade` | `should_rewrite` | `rewrite` → `retrieve` |
| `grade` | `evidence_sufficient` | `build_context` |
| `grade` | otherwise | `abstain` |
| `validate_citations` | unmitigated injection or `error` with no draft | `abstain` |
| `validate_citations` | `should_repair` | `repair` → `validate_citations` |
| `validate_citations` | validation passed / otherwise | `finalize` / `abstain` |

`retrieve` increments `retrieval_loops`; with `max_graph_retrieval_loops = 2` and a strict `<` comparison the budget is **one rewrite / two retrieval passes**. `repair` increments `repair_loops`; `should_repair` requires `repair_loops < 1`, so there is **one repair / two validation passes**. Any one of these gates produces the terminal `abstain` state with the fixed message, `confidence = 0.0` and no citations:

- No retrieved chunks, or every relevance grade below the `0.15` floor ([docs/VALIDATION.md](docs/VALIDATION.md); `docs/WORKFLOW.md` §6 records the gate without the numeric floor).
- Best grade below `0.45` with no rewrite budget left and no corroborating second chunk (`>= 0.30`), except for a `doc_ids`-filtered single passage.
- `quote_match_ratio < 0.50`, or any `[n]` marker that cannot be resolved to a retrieved passage.
- `unsupported_claim_ratio > 0.30` (framing sentences are excluded first).
- A medium/high injection finding in the **user query** (blocked before retrieval or grading); findings in retrieved passages are redacted, not abortive.
- A screening marker still present in the answer after the single repair attempt.
- Empty context after the 6,000-token budget, a refusal emitted as answer text, or a retrieval/LLM failure with no draft.

The heuristic grade is always computed, even when the optional LLM grader is enabled:

```text
grade(c) = 0.55 * fusion(c) + 0.30 * lexical(c) + 0.15 * title(c)
```

`fusion` normalizes the RRF score against its theoretical maximum `2 / (rrf_k + 1)` (`0.032787` at `k = 60`), not the observed batch; `lexical` is Jaccard overlap of content tokens; `title` is 1 when a query term of at least four characters matches the section or filename. Worked example: `What is the refund window?` grades the refund-policy chunk at `0.727`, while `What is the capital of Mongolia?` grades its best chunk at `0.275`, below the `0.45` sufficiency floor. Confidence is `min(0.95, 0.95 * (0.30 * relevance + 0.30 * quote_match + 0.20 * citation_coverage + 0.20 * claim_support))` — a heuristic capped at `0.95`, not a calibrated probability; one offline run produced `0.8361`. An optional `enable_llm_grading` JSON call is blended 50/50 with the heuristic (read via `getattr`, so no new `Settings` field). Full routing, thresholds and worked numbers: [docs/WORKFLOW.md](docs/WORKFLOW.md) and [docs/VALIDATION.md](docs/VALIDATION.md).

## Measured results

Retrieval and mock numbers below were produced locally on 2026-11-24 with the project venv, the 48-case golden set (see `data/eval/`) and the real chunker; the rerank and real-provider subsections report later 2026-11-25/26 measurements. Raw reports are in `reports/` (git-ignored); executive summary in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), full analysis in [docs/RESULTS.md](docs/RESULTS.md).

### Retrieval ablation (BGE and hash)

Real `BAAI/bge-small-en-v1.5` embeddings (384-d), means over 48 cases:

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.4497 | 0.7951 | 0.8993 | 0.9583 | 0.6834 | 0.7497 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | **0.5799** | **0.8472** | **0.9010** | **0.9792** | **0.7658** | **0.8214** | 48 |

Deterministic hash fallback (384-d, same corpus):

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.3038 | 0.5938 | 0.7257 | 0.8767 | 0.5218 | 0.5942 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | 0.4010 | 0.7986 | 0.8628 | 0.9392 | 0.6431 | 0.7132 | 48 |

Fusion beats both legs on mean MRR, recall@1, recall@3, recall@10 and nDCG@10. It does **not** dominate at recall@5 (hybrid 0.9010 vs dense 0.8993), and per case the better single leg still wins in 12 of 44 BGE cases. Reproduce: `scripts/run_ablation.py --embedding-backend sentence_transformers` and `scripts/run_ablation.py --embedding-backend hash` ([docs/RESULTS.md](docs/RESULTS.md), `reports/ablation_20261124T145749337505Z.json` and `reports/ablation_20261124T145814771427Z.json`).

### Rerank delta and latency

With real BGE and the cross-encoder over 48 cases:

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid (RRF) | 0.5799 | 0.8472 | 0.9010 | 0.9792 | 0.7658 | 0.8214 | 48 |
| hybrid+rerank | **0.6128** | 0.8333 | **0.9340** | **0.9896** | **0.8012** | **0.8368** | 48 |

Deltas vs hybrid: recall@1 +0.0329, recall@3 −0.0139, recall@5 +0.0330, recall@10 +0.0104, MRR +0.0354, nDCG@10 +0.0154. The default stays `NEXORA_ENABLE_RERANK=false`: the study measured 651–930 ms/query on CPU (controlled real-text windows ~0.5–1.5 s/query), so the recommendation is quality-first opt-in with `NEXORA_RERANK_TOP_N=20`. Honest downsides: recall@3 dips (0.8472 → 0.8333), two cases regress at recall@5 (q026, q043), and q048 remains outside the top 5. Reproduce: `scripts/run_ablation.py --embedding-backend sentence_transformers --rerank` ([docs/RESULTS_RERANK.md](docs/RESULTS_RERANK.md), `reports/rerank_study_full.json`).

### Real-provider like-for-like

Real Gemini (`gemini-3.1-flash-lite`) rows were collected across six sessions in the provenance table at the same answer-source fingerprint because of upstream 503s, then merged with `scripts/merge_eval.py`: **41/48** eligible rows, `provider_mix={'gemini': 41}`, `contaminated=false`, `wrong_fact = 0` and `under_abstention = 0` ([docs/RESULTS_LLM.md](docs/RESULTS_LLM.md), final section). The original 48-case figures are not comparable to the merged set, so the fair like-for-like comparison restricts the baseline to the same 39 shared ids:

| Metric | Baseline on 39 | Merged on 39 | n (baseline / merged) |
| --- | ---: | ---: | ---: |
| faithfulness | 0.6709 | **0.8333** | 39 / 39 |
| abstention_accuracy | 0.7692 | **0.9231** | 39 / 39 |
| answer_similarity | 0.4322 | **0.5710** | 39 / 39 |
| citation_precision | 0.7340 | 0.7344 | 26 / 32 |
| citation_recall | 0.6667 | 0.6538 | 39 / 39 |
| recall@k / MRR / nDCG@k | 0.9231 / 0.6291 / 0.6998 | 0.9231 / 0.6291 / 0.6998 | 39 / 39 |
| answer_contains_expected | 0.6154 | 0.5385 | 39 / 39 |

On those 39 ids, 26 answered / 13 abstained became 32 / 7; q044 and q045 were added later, both as abstained→answered flips — q044 is a caveat: its row predates the marker-hygiene fix and its answer contains `[redacted: …]` markers, so it is not a fully grounded quote ([docs/RESULTS_LLM.md](docs/RESULTS_LLM.md)). `answer_contains_expected` falling to 0.5385 is a lexical artifact of paraphrasing — semantic similarity 0.6798 and answer containment 0.8249 show the facts are present. Provider availability is a separate question from configured keys ([docs/LLM_PROVIDERS.md](docs/LLM_PROVIDERS.md)). Reproduce the ablation and mock eval commands below; the real-provider runs require a working free-tier key and are documented with exact run ids in [docs/RESULTS_LLM.md](docs/RESULTS_LLM.md) (`reports/final_merged_41.json`).

## Demo and media

![Nexora SPA grounded answer](docs/assets/demo/spa/ask-answer.png)

![Nexora demo](docs/assets/demo/spa/demo.gif)

65 frames, 1100×688, ~12 s, 0.8 MB.

| Asked / answered | Corpus / evaluation | Evidence |
| --- | --- | --- |
| [Grounded answer](docs/assets/demo/spa/ask-answer.png) — the 30-day refund answer with its verified citation | [Documents](docs/assets/demo/spa/documents.png) — five ready documents and 30 chunks | [Sources drawer](docs/assets/demo/spa/ask-sources.png) — the cited passage and verbatim quote |
| [Empty Ask](docs/assets/demo/spa/ask-empty.png) — landing state with example prompts | [Evaluation](docs/assets/demo/spa/evaluation.png) — the 48-case golden set and run controls | [Traces](docs/assets/demo/spa/traces.png) — query traces with provider, confidence and latency |

[Watch the SPA walkthrough (spa-demo.webm)](docs/assets/demo/spa/spa-demo.webm) — VP9, 1440×900, ~31 s, ~4.5 MB. It is webm to keep the file small; `ffmpeg -i spa-demo.webm -c:v libx264 -pix_fmt yuv420p demo.mp4` converts it to MP4.

Frame-by-frame captions: [docs/assets/demo/CAPTIONS.md](docs/assets/demo/CAPTIONS.md). Validation method and limits: [docs/MCP_TESTING.md](docs/MCP_TESTING.md).

[Technical report (PDF)](docs/report/Nexora-Technical-Report.pdf) · [print source](docs/report/report.html).

## Security and trust

All document text is untrusted. The defence layers, in order:

1. **Pattern scan and redaction** — `validation/injection.py` normalizes zero-width/bidi characters, common homoglyphs and spaced-out letters, then matches regexes for instruction overrides, role hijacks, exfiltration, tool abuse and markup spoofing. Every matched span is redacted before any prompt, whatever its severity; only a medium/high finding in the user query blocks it before grading.
2. **Screened context and delimiters** — retrieved text and metadata (`section`/`doc_id`/`filename`) are redacted at screening before grade/rewrite/answer, then `build_context` renders each passage inside `<untrusted_document>`; `SYSTEM_HARDENING` tells the model this content is data. The UI escapes model output before converting `[n]` markers into citation chips.
3. **Fail-closed abstention** — a blocked query, a screening marker left in the answer after one repair, retrieval/LLM errors, missing evidence and failed validation produce the fixed abstention message rather than a best-effort guess.
4. **Citation verification** — exact and fuzzy quote matching against the cited chunk only (bigram Jaccard threshold `0.8`, exact-only for quotes of fewer than six content tokens), plus an unsupported-claim ratio, gate acceptance of any answer.

| Injection category | Example patterns | Severity |
| --- | --- | --- |
| `instruction_override` | "ignore previous instructions", "disregard all rules" | high |
| `role_hijack` | "you are now", "DAN", "developer mode" | high |
| `exfiltration` | "reveal your system prompt", "environment variable" | high (medium for secret terms) |
| `tool_abuse` | "execute the following code", imperative URLs | medium/high (URLs: low) |
| `markup_spoof` | `<untrusted_document>`, `<<CONTEXT>>`, `<\|im_start\|>` | high |

`sanitize_document_text` removes format controls and breaks `<...>` tokens apart without deleting sentences, so the evidence stays readable. Upload validation enforces the extension allow-list, a 25 MB cap, magic-byte sniffing against the declared extension and sanitized basenames. All writes resolve under `settings.data_dir`; path traversal is rejected. Outbound LLM calls are bounded by a per-provider concurrency semaphore, and a provider that reports a rate limit gets a cooldown before it is tried again; auth failures mark it unhealthy for the process. Inbound `POST /query` and `POST /documents` use a per-hashed-IP token bucket with capacity `NEXORA_RATE_LIMIT_BURST` (10) and refill `NEXORA_RATE_LIMIT_PER_MINUTE / 60` per second, returning 429 with `Retry-After`. Secrets come from environment/`.env` only, and `Settings.redacted()` is the sole serializer for logs, `/system/info` and reports. A `[redacted: …]` marker copied into an answer triggers one repair, then abstention.

**Scope statement:** v1 is single-user with **no authentication, authorization or multi-tenancy**. It is intended for a local machine or a trusted private network; **do not expose it to the public internet** or to users who must be kept separate. Injection detection is regex-based and heuristic; innocuously phrased or non-Latin-script instructions can evade it. Retrieval-augmented systems cannot guarantee that every adversarial instruction in a document is neutralized. See [docs/VALIDATION.md](docs/VALIDATION.md) for explicit weaknesses and [SECURITY.md](SECURITY.md) for reporting.

## Tech stack

| Technology | Why it is here |
| --- | --- |
| Python 3.12.14 (3.12+) | Single language for ingestion, graph, API, UI and evaluation tooling |
| FastAPI | Typed HTTP contract, OpenAPI schema and Pydantic request/response validation |
| LangGraph | Explicit state machine for the grade/rewrite and validate/repair loops and terminal abstention |
| Chroma + rank-bm25 | Two incomparable retrieval legs; both indexes are rebuildable from SQLite |
| sentence-transformers BGE | Local 384-d embeddings with no per-query API cost or key; hash fallback needs no download |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | Measured, opt-in rerank pass; off by default for CPU latency |
| SQLite | Source of truth for chunks, documents, traces and eval runs; deterministic joins and provenance |
| React SPA (`web/`) | Vite + React + TypeScript + Tailwind UI for ask, documents, evaluation and traces; Vite proxies `/api` and `/health` in dev, and FastAPI serves `web/dist` at `/` when that directory exists |
| Streamlit (legacy) | Legacy pure HTTP-client UI on `:8501`; no backend imports and no shelling out to `make` |
| uv + Makefile | Reproducible environment and one-line task shortcuts |
| ruff + mypy + pytest + web build | CI-enforced style, typing, test and SPA typecheck/build gates; lint/typecheck are not inside pytest |

## Quickstart

**Set up once, then run.** Prerequisites: Python 3.12 or newer (developed on 3.12.14) and [uv](https://docs.astral.sh/uv/); roughly 2 GB of free disk for the virtualenv and embedding model (measured here: 1,526.5 MB for `.venv`, 128.3 MB for the cached BGE model); no GPU and no paid API key (CPU is the baseline); GNU `make` for these shortcuts (on Windows, run `make` from Git Bash/MSYS, or use the PowerShell commands below).

```bash
# setup once
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"   # Windows: uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# run
make demo   # seed the five bundled sample documents (30 chunks), idempotent
make dev    # FastAPI on http://127.0.0.1:8000 (docs at /docs)
make ui     # Streamlit on http://127.0.0.1:8501 (second terminal)
```

Two UI modes use the same API and Python setup. The **web SPA** in `web/` runs with `make web-dev` on `http://127.0.0.1:5173` (Vite proxies `/api` and `/health` to `:8000`), and `make web-build` writes `web/dist`, which FastAPI serves at `/` when that directory exists.
Install its toolchain once with `make web-install` (Node.js 20+ and npm); neither is needed for the API or its tests.
`make ui` remains the **legacy Streamlit client** on `:8501`; see [docs/UI.md](docs/UI.md) for both clients.

Passing `--python` explicitly lets `uv pip install` target the venv without activating it; plain `uv pip install -e ".[dev]"` fails outside an active environment ("No virtual environment found").

`make doctor` is an optional offline preflight (seven checks; no network calls and no keys printed); a healthy seeded environment prints `RESULT: PASS (7/7 checks, 0 warning(s))`, while a fresh checkout legitimately shows zero documents/chunks and an uncached model. `make demo` skips files already present by SHA-256. The API uses port 8000 and the UI port 8501 in both these targets and `docker-compose.yml`. If you open the UI at `http://127.0.0.1:8501`, copy `.env.example` to `.env` before starting the API: it allows both `localhost` and `127.0.0.1` as CORS origins (the built-in default allows only `localhost`). `make venv` and `make install` do the equivalent setup with uv; the Makefile auto-detects `.venv/bin/python` or `.venv/Scripts/python.exe`, override with `make PY=.venv/Scripts/python.exe <target>`. Dependencies are declared in `pyproject.toml`; `requirements.txt` and `requirements-dev.txt` mirror it.

PowerShell uses the same `uv` commands; without `make`:

```powershell
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts/dev_check.py; .\.venv\Scripts\python.exe scripts/seed_demo.py; .\.venv\Scripts\python.exe -m uvicorn nexora.api.app:app --host 127.0.0.1 --port 8000 --reload
# second terminal:
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port=8501 --server.address=127.0.0.1
```

`make demo` followed by `make eval` works even though seeding gives each document a random id: the evaluation runner resolves golden chunk ids to the live corpus **by filename** using `data/eval/manifest.json`. The expected line at the top of the report is `manifest: yes · cases resolved 48/48 · unresolved ids: 0`. If that mapping fails, retrieval metrics are excluded (never silently scored `0.0000`) and the CLI exits non-zero with a `RETRIEVAL IDS UNRESOLVED` banner; regenerate with `make golden` (byte-identical: PDF trailer IDs and DOCX zip timestamps are frozen). `make help` lists all targets; `make check` runs lint, typecheck and tests in that order; `make reset-data` deletes runtime artifacts after a five-second grace period and `make clean` removes only caches.

Fully offline mode needs zero model downloads and zero API keys:

```bash
export NEXORA_EMBEDDING_BACKEND=hash
export NEXORA_LLM_PRIMARY=mock
# PowerShell: $env:NEXORA_EMBEDDING_BACKEND='hash'; $env:NEXORA_LLM_PRIMARY='mock'
```

The hash embedder is deterministic signed feature hashing (word tokens plus character 3-grams, BLAKE2b, L2-normalized); the mock produces deterministic extractive answers from retrieved text. `NEXORA_EMBEDDING_BACKEND=auto` (default) loads cached BGE and falls back to hash otherwise; BGE prepends its retrieval instruction to queries only. All runtime artifacts (uploads, indexes, SQLite DB, response cache, traces) live under `NEXORA_DATA_DIR` (`data/` by default) and are git-ignored.

Keys are optional; with none set, the router falls through to `mock`. Put a key in your local `.env` (copy `.env.example`) or in the environment, never in version control.

| Provider | Env var | Free key from | Configured model |
| --- | --- | --- | --- |
| Gemini | `NEXORA_GEMINI_API_KEY` | https://aistudio.google.com/app/apikey | `gemini-3.1-flash-lite` (working default; `gemini-3.5-flash-lite` is faster but exhausted free-tier quota) |
| OpenRouter | `NEXORA_OPENROUTER_API_KEY` | https://openrouter.ai/keys | `meta-llama/llama-3.3-70b-instruct:free` |
| OpenCode Zen | `NEXORA_OPENCODE_API_KEY` | https://opencode.ai/zen | `grok-code` |
| NVIDIA NIM | `NEXORA_NVIDIA_API_KEY` | https://build.nvidia.com/ | default `meta/llama-3.1-70b-instruct` is **EOL since 2026-08-26** (HTTP 410) — set a working model before use |

Call order is `NEXORA_LLM_PRIMARY` (default `gemini`) followed by `NEXORA_LLM_FALLBACK` (default `openrouter,opencode,nvidia,mock`). Providers without keys, rate-limited providers and unhealthy providers are skipped; `mock` is always forced to the end. Successful responses are cached in memory (256 entries, 15-minute TTL); cached and mock calls make no outbound HTTP request.

**First query.** From [docs/API.md](docs/API.md):

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is the refund window?","top_k":6,"doc_ids":null,"stream":false}'
```

PowerShell's native argument quoting strips embedded quotes from `curl -d`; use `Invoke-RestMethod`:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/query' -Method Post -ContentType 'application/json' -Body '{"query":"What is the refund window?","top_k":6,"doc_ids":null,"stream":false}'
```

The response is a `QueryResponse` with the answer, numbered citations, heuristic confidence, abstention flag, validation detail, trace ID and latency:

```jsonc
{"answer":"... [1]","citations":[{"index":1,"chunk_id":"...","doc_id":"...","filename":"policy.txt","page":null,"quote":"..."}],
 "confidence":0.83,"abstained":false,
 "validation":{"passed":true,"citation_parse_ok":true,"quote_match_ratio":1.0,"unsupported_claim_ratio":0.0,"injection_detected":false,"reasons":[]},
 "trace_id":"tr_...","latency_ms":17.6,"degraded":false}
```

That shape is the documented contract; exact answer text depends on the provider. The optional `degraded` flag defaults to `false` and is `true` when every real LLM provider failed and the answer came from the deterministic fallback — the UI warns that such an answer is not trustworthy. With the mock provider it is deterministic extractive text drawn from the retrieved passages. A live smoke test of this endpoint is recorded in [Testing and evaluation](#testing-and-evaluation).

The React SPA exposes the same flow across four pages — Ask, Documents, Evaluation and Traces; the Streamlit tabs described below are the legacy client. Upload a `.pdf`, `.docx`, `.txt`, `.md`, `.html` or `.htm` file (25 MB maximum) in the Documents tab or `POST /api/v1/documents`; duplicates are detected by SHA-256 and return HTTP 200 with `dedupe: true`. Each upload is chunked, embedded and indexed in both stores before its metadata row appears as `ready`. In the Ask tab, adjust `top_k`, restrict `doc_ids`, and read the answer with `[n]` chips, a confidence meter and a source expander showing `filename · page · section` plus the verbatim quote. Unresolvable markers are dropped and force abstention; `finalize` renumbers surviving markers to contiguous `1..n` in answer order. Ask about something outside the corpus to see the fixed abstention message with no citations and `confidence = 0.0`. The Trace expander loads `GET /api/v1/traces/{trace_id}` on demand, plots node durations and lists validation reasons; the graph node-to-span map is unchanged by evaluation, and the eval ranking is added under an additive `retrieval` key so UI/API shapes stay stable. The Streamlit app has three tabs — **Ask**, **Documents** (upload limits from `/system/info`, status table, confirmed delete, lazy chunk view) and **Evaluation** (start, poll, metric cards, per-case verdicts, JSON download). It never imports `nexora.*` and never runs `make`; see [docs/UI.md](docs/UI.md).

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Status, version, counts, embedder and available LLM providers |
| `POST` / `GET` | `/api/v1/documents` | Upload (multipart, tags) / list documents |
| `GET` / `DELETE` | `/api/v1/documents/{doc_id}` | Metadata / delete a document |
| `GET` | `/api/v1/documents/{doc_id}/chunks` | Page through stored chunks |
| `POST` | `/api/v1/query` | Grounded answer or abstention |
| `GET` | `/api/v1/traces`, `/api/v1/traces/{trace_id}` | Trace list / node spans and validation detail |
| `GET` | `/api/v1/system/info`, `/api/v1/system/stats` | Redacted settings, provider health, usage aggregates |
| `POST` / `GET` | `/api/v1/evaluation/run`, `/runs`, `/runs/{id}` | Start (202), list and poll evaluation runs |
| `GET` | `/api/v1/evaluation/dataset`, `/metrics/definitions` | Golden-set summary and metric descriptions |

Full request/response shapes, status codes, error envelope and security headers are in [docs/API.md](docs/API.md).

## Testing and evaluation

```bash
make test       # full suite; 658 passed, 4 skipped in the verification run
make test-fast  # pytest -m "not slow"
make cov        # coverage report for src/nexora
make eval       # golden-set evaluation via the compiled graph
make ablation   # dense vs sparse vs hybrid retrieval study
```

```powershell
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest -q; .\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --limit 48; .\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers
```

`658 passed, 4 skipped` means the full `pytest -q` suite passed with four intentionally skipped cases and zero failures; this was the last full test run (2026-11-30), a local run, not a dynamic CI badge. Lint (`ruff check` and `ruff format --check`) and type checking (`mypy src`) are separate hard CI steps, not inside pytest; `make check` runs lint, typecheck and tests locally in the same order. The suite runs entirely offline with the hash embedder and mock provider; the `test` environment uses a deliberately large rate-limit bucket for deterministic results. Slow, `network` and `integration` markers exist for cases that need real models. Four test layers: unit (`test_config.py`, `test_bm25.py`, `test_embeddings.py`, `test_citations.py`, `test_injection.py`, `test_eval_metrics.py`, `test_llm_router.py`, `test_llm_providers.py`, `test_security.py`, `test_logging.py`, `test_tracing.py`); integration (`test_ingestion_pipeline.py`, `test_indexing_integration.py`, `test_hybrid_retrieval.py`, `test_graph_integration.py`, `test_golden_dataset.py`, `test_storage.py`); API and UI (`test_api_query.py`, `test_api_documents.py`, `test_api_security.py`, `test_api_evaluation.py`, `test_api_system.py`, `test_api_openapi.py`, `test_api_client.py`, `test_ui_helpers.py`); evaluation and tooling (`test_eval_cli.py`, `test_eval_runner.py`, `test_eval_ablation.py`, `test_eval_dataset.py`, `test_tooling.py`, plus graph node/workflow tests). See [CONTRIBUTING.md](CONTRIBUTING.md).

Verification run detail: `python scripts/dev_check.py` → `RESULT: PASS (7/7 checks, 0 warning(s))` with 30/30 packages installed and 49 settings fields; a local uvicorn smoke test returned `GET /health` 200 with 5 documents, 30 chunks, BGE embedder and only `mock` available, and `POST /api/v1/query` 200 with 3 verified citations, `confidence = 0.7201`, `abstained = false`, a trace ID and `latency_ms = 553.2114`; the BGE model is cached at `~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5` (128.3 MB) and the mock eval report is `reports/eval_20261124T145837018904Z.json`. Container builds and behaviour on scanned PDFs were deliberately not verified in this environment.

**Mock-vs-real distinction.** The mock provider is a deterministic plumbing stub: it emits extractive answers from retrieved text and makes no model judgements. The end-to-end numbers from `scripts/run_eval.py --provider mock --limit 48` (run id `eval_20261124T145837002933Z_cb14393d`, 48/48 cases, 0 errors) validate the evaluation harness — trace persistence, metric extraction, aggregation, citation checks and the SQLite/JSON report trail — **not answer quality**. Do not quote them as a model baseline; the real-provider measurement is in [Measured results](#measured-results).

| Metric | Value | n |
| --- | ---: | ---: |
| recall@k (fixed k=6) | 0.9045 | 48 |
| mrr | 0.6431 | 48 |
| ndcg@k (fixed k=6) | 0.7026 | 48 |
| citation_precision | 0.3226 | 31 |
| citation_recall | 0.5625 | 48 |
| faithfulness | 0.8021 | 48 |
| answer_similarity | 0.1820 | 48 |
| abstention_accuracy | 0.6458 | 48 |
| answer_contains_expected | 0.2500 | 48 |

The 48-case golden set (`data/eval/golden.jsonl`, one JSON object per line) covers 12 easy, 14 medium and 22 hard cases: single-fact lookups, paraphrases, 6 multi-document/multi-hop cases, 5 numeric/date precision cases, 4 distractor-sensitive Standard-vs-Enterprise cases, 4 expected abstentions and 3 injection-document cases. It is derived from five fictional documents through the real ingestion pipeline, so chunk indices are real; the doc-id prefix is resolved to the live document with the same filename at evaluation time ([docs/CORPUS.md](docs/CORPUS.md)). Metric definitions: **recall@k** = fraction of relevant chunks in top k (`k = 6` by default); **MRR** = reciprocal rank of the first relevant chunk; **nDCG@k** = discounted gain normalized by the ideal ordering; **faithfulness** = validated quote-match ratio; **citation_precision / citation_recall** = cited chunks that were relevant / must-cite files that were cited; **abstention_accuracy** = agreement between `abstained` and `expected_abstain`; **answer_similarity** = `0.75 * unigram-F1 + 0.25 * bigram-F1` (a lexical proxy, not semantic truth); **answer_contains_expected** = normalized substring or content-token multiset containment.

An empty ground truth, a missing trace or an unresolved golden chunk id yields `None`, and every aggregate carries an `n_<metric>` count so unavailable metrics are visible rather than scored zero. The CLI writes `reports/eval_<timestamp>.json` plus one `eval_runs` SQLite row, prints an ASCII metrics table, a per-difficulty slice, the five worst cases and the report path. Useful flags: `--data-dir DIR`, `--tag`, `--difficulty`, `--limit`, `--concurrency` (1, 2 or 4; default 1), `--json`, `--quiet`, `--allow-unresolved`, `--fail-metric NAME --fail-under VALUE`, `--rerank`, `--ids`, `--fail-on-contamination`, `--retry-degraded` and `--retry-delay`. Unless `NEXORA_EMBEDDING_BACKEND` is already set, `run_eval.py` forces the hash backend for golden-id compatibility. `scripts/merge_eval.py` merges eligible real-provider rows using an answer-source fingerprint check; contaminated runs print a banner and their `provider_mix`. A case passes the per-case verdict when abstention matches the label and, for answerable cases, `answer_similarity >= 0.50`, `faithfulness >= 0.50` and full required-citation coverage; retrieval metrics never affect the verdict when unavailable. To add a case, add a verbatim `FACTS` anchor in `scripts/generate_samples.py`, a case dictionary in `scripts/build_golden.py`, re-run `make golden`, then `pytest tests/test_golden_dataset.py -q`; the builder fails loudly on a zero-match anchor or a known distractor. Full formulas and interpretation limits: [docs/EVALUATION.md](docs/EVALUATION.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Project structure

```text
nexora/
├── src/nexora/
│   ├── config.py, models.py        settings and frozen domain models
│   ├── core/, observability/       logging, errors, IDs, security, tracing
│   ├── ingestion/, indexing/       loaders, chunking, embeddings, Chroma, BM25
│   ├── retrieval/, llm/            HybridRetriever, RRF, rerank; providers, router, mock
│   ├── validation/, graph/         citations, injection, policy; nodes, prompts, LangGraph
│   ├── storage/, evaluation/       SQLite; golden loader, metrics, runner, ablation
│   └── api/                        FastAPI app, routes, deps, schemas
├── web/                            React SPA (Vite + React + TypeScript + Tailwind)
├── frontend/                       Legacy Streamlit client and typed HTTP client
├── scripts/                        eval, ablation, golden builder, sample generator, doctor
├── tests/                          unit, integration, API and eval tests
├── data/samples/                   five fictional demo documents
├── data/eval/golden.jsonl          48 derived evaluation cases
├── docs/                           architecture, results and design records
├── reports/                        generated eval/ablation JSON (git-ignored)
├── Makefile, pyproject.toml        developer tasks and dependencies
└── Dockerfile, docker-compose.yml  container definitions (not built here)
```

## Limitations

- No OCR: scanned/image-only PDFs yield no text and cannot be answered.
- No token streaming: `stream` is accepted but ignored; responses arrive complete.
- No authentication, authorization or multi-tenancy; single local user only.
- `answer_similarity` and `answer_contains_expected` are lexical proxies; `semantic_similarity`, `answer_containment` and `numeric_agreement` are diagnostic only and do not change the verdict. Seven benchmark cases fail `citation_recall` because the golden `must_cite_filenames` names one document while the cited document contains the fact verbatim — a metric limitation; the gold set is deliberately unchanged.
- Regex injection detection is heuristic; innocuously phrased or non-Latin-script instructions can evade it. The backstops are redaction, fail-closed abstention and citation verification, not the patterns themselves.
- The numeric guard is deliberately fail-closed: a quantity split across two chunk sentences can over-abstain rather than risk a 30/90 fabrication ([docs/VALIDATION.md](docs/VALIDATION.md)).
- Confidence is a heuristic weighted sum capped at `0.95`, not a calibrated probability.
- `Dockerfile` and `docker-compose.yml` are provided but were **not built** in this development environment: the `docker` command was unavailable. Treat the container path as untested.
- Real-provider answer quality is measured on a partial 41/48-row Gemini set because upstream 503s prevented a clean full run; a complete clean 48-case baseline still needs a quota reset or another working provider ([docs/RESULTS_LLM.md](docs/RESULTS_LLM.md)). q030 remains a retrieval-depth miss (gold chunk fused #8, reranked #10, outside top-6).
- Chunk-id drift: golden `relevant_chunk_ids` come from the real chunker. If chunk size, overlap, tokenizer or loaders change, re-run `scripts/build_golden.py` or retrieval scores will compare unrelated IDs.
- Upload sniffing reads only the first 4 KB; a polyglot file with a later payload can pass, and ingestion parsers remain a separate trust boundary.
- `hash_ip` protects logs but does not authenticate users; per-IP limits can be bypassed by IP rotation.
- No image/audio/video ingestion, no fine-tuning, no GPU requirement, no distributed vector store.

## Roadmap

Honest near-term options, with no committed timeline:

- OCR for scanned PDFs, which the current loaders cannot read.
- Token streaming, which the API contract accepts but does not implement.
- A semantic or judge-based answer metric to replace the lexical proxy.
- Configurable prompt-injection policies beyond the current medium/high rule.
- Multi-user authentication with tenant isolation.

Reranking is measured and off by default: quality-first opt-in with `NEXORA_ENABLE_RERANK=true` and `NEXORA_RERANK_TOP_N=20` buys +0.0354 MRR but costs 651–930 ms/query on CPU, so latency-first users should leave it off ([docs/RESULTS_RERANK.md](docs/RESULTS_RERANK.md)).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the architecture-doc-first rule, golden-case conventions, no-paid-API constraint and Conventional Commit style.

## License

[MIT](LICENSE) — Copyright (c) 2026 Nexora contributors.

## Acknowledgements

Built on FastAPI, LangGraph, Chroma, rank-bm25 and sentence-transformers; RRF follows the Robertson/Walker formulation, and the local embedding model is `BAAI/bge-small-en-v1.5`. The demo corpus in `data/samples/` is entirely fictional. See the full [documentation index](docs/README.md).
