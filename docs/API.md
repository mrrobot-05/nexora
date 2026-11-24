# Nexora HTTP API (v1)

The FastAPI service is the **only** backend entrypoint. `frontend/api_client.py`
consumes exactly the response shapes below — field names and nesting are a
contract, not a suggestion. Unknown response fields are ignored by the UI, but
every field the UI reads is present here.

Base URL: `http://127.0.0.1:8000` (`NEXORA_API_BASE_URL`).
Interactive docs: `http://127.0.0.1:8000/docs`.
Machine-readable schema: `http://127.0.0.1:8000/openapi.json`.
Run locally: `uvicorn nexora.api.app:app --port 8000`.

## Endpoints

| Method | Path | Request body | Response (2xx) | Other status codes |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | — | `HealthResponse` (200) | 503 `HealthResponse` with `status:"degraded"` |
| `GET` | `/api/v1/documents` | query: `limit` (1–100, default 50), `offset` (≥0), `status` ∈ `pending,processing,ready,failed` | `DocumentListResponse` (200) | 422 |
| `POST` | `/api/v1/documents` | multipart: `file` (required), `tags` (optional comma-separated text) | `UploadResponse` (201; **200** on dedupe) | 413, 415, 422 |
| `GET` | `/api/v1/documents/{doc_id}` | — | `DocumentMeta` (200) | 404 |
| `DELETE` | `/api/v1/documents/{doc_id}` | — | `DeleteResponse` (200) | 404 |
| `GET` | `/api/v1/documents/{doc_id}/chunks` | query: `limit` (1–1000, default 100), `offset` (≥0) | `ChunkListResponse` (200) | 404, 422 |
| `POST` | `/api/v1/query` | `QueryRequest` JSON | `QueryResponse` (200) | 422, 429 |
| `GET` | `/api/v1/traces` | query: `limit` (1–100, default 20), `offset` (≥0) | `TraceListResponse` (200) | 422 |
| `GET` | `/api/v1/traces/{trace_id}` | — | `TraceDetail` (200) | 404 |
| `GET` | `/api/v1/system/info` | — | `SystemInfoResponse` (200) | — |
| `GET` | `/api/v1/system/stats` | — | `SystemStatsResponse` (200) | — |
| `POST` | `/api/v1/evaluation/run` | `EvalRunRequest` JSON (all fields optional) | `EvalStartResponse` (**202**) | 409 (run in flight), 422 |
| `GET` | `/api/v1/evaluation/runs` | — | `EvalRunListResponse` (200) | — |
| `GET` | `/api/v1/evaluation/runs/{run_id}` | — | `EvalRunDetail` (200) | 404 |
| `GET` | `/api/v1/evaluation/dataset` | — | `DatasetSummary` (200) | 404 (golden file missing) |
| `GET` | `/api/v1/evaluation/metrics/definitions` | — | `MetricDefinitionsResponse` (200) | — |
| `GET` | `/docs`, `/openapi.json` | — | Swagger UI / OpenAPI JSON (200) | — |

Evaluation routes (`/api/v1/evaluation/*`) are mounted from
`nexora.api.routes.evaluation`. Their request and response models are defined
in that module (not in `nexora.api.schemas`) so the evaluation stage owns its
whole HTTP contract.

## Response shapes

All shapes are Pydantic models in `nexora.api.schemas`; the frozen domain models
(`DocumentMeta`, `Chunk`, `Citation`, `ValidationResult`, `QueryRequest`,
`QueryResponse`) are re-exported from `nexora.models`.

```jsonc
// HealthResponse — GET /health
{"status":"ok","version":"0.1.0","documents":2,"chunks":7,
 "embedder":"hash","llm":{"primary":"mock","available":["mock"]}}

// UploadResponse — POST /api/v1/documents
{"document":{ /* DocumentMeta */ },"dedupe":false,"chunks":3}
// DocumentMeta: doc_id, filename, sha256, mime, size_bytes, pages, chunks,
//               status, created_at (ISO 8601), tags (string[])

// DocumentListResponse / ChunkListResponse
{"items":[ /* DocumentMeta / Chunk */ ], "total":2, "limit":50, "offset":0}  // documents
{"items":[ /* Chunk */ ], "total":7}                                          // chunks
// Chunk: chunk_id, doc_id, text, page, section, chunk_index, token_count, metadata

// DeleteResponse
{"deleted":true,"doc_id":"doc_..."}

// QueryRequest → QueryResponse
{"query":"What is the refund window?","top_k":null,"doc_ids":null,"stream":false}
{"answer":"... [1]","citations":[{"index":1,"chunk_id":"...","doc_id":"...",
  "filename":"policy.txt","page":null,"quote":"..."}],"confidence":0.83,
  "abstained":false,
  "validation":{"passed":true,"citation_parse_ok":true,"quote_match_ratio":1.0,
    "unsupported_claim_ratio":0.0,"injection_detected":false,"reasons":[]},
  "trace_id":"tr_...","latency_ms":17.6,"degraded":false}

// TraceListResponse item (TraceSummary)
{"trace_id":"tr_...","query":"refund window","abstained":false,"confidence":0.83,
 "latency_ms":17.6,"provider":"mock","model":null,"created_at":"2026-..."}

// TraceDetail — GET /api/v1/traces/{trace_id}
{"trace_id":"tr_...","query":"...","answer":"...","citations":[...],
 "validation":{...},"graph":{"retrieve":{"duration_ms":2.1,"status":"ok"}},
 "metrics":{"retrieve":2.1},"created_at":"2026-..."}

// SystemInfoResponse — GET /api/v1/system/info
{"app":"Nexora","version":"0.1.0","environment":"test",
 "settings":{ /* Settings.redacted(): *_api_key values are "set"/"unset" */ },
 "providers":[{"name":"mock","available":true,"healthy":true,
   "cooldown_remaining_s":0.0,"failures":0,"successes":1}],
 "index":{"chunks":7,"documents":2,"embedder":"hash","fingerprint":"v1-..."},
 "storage":{"data_dir":"...","uploads_dir":"...","index_dir":"...",
   "db_path":"...","trace_dir":"...","documents":2,"chunks":7}}

// SystemStatsResponse — GET /api/v1/system/stats
{"documents":{"total":2,"ready":2,"failed":0,"processing":0},
 "chunks":7,
 "queries":{"total":1,"abstained":0,"abstain_rate":0.0,
   "p50_latency_ms":17.6,"p95_latency_ms":17.6,"avg_confidence":0.83},
 "providers":{"requests":1,"successes":1,"failures":0, /* ...router counters */}}
```

`degraded` defaults to `false`. It is `true` only when every real LLM provider
failed and the answer came from the deterministic fallback; clients should show
it as a warning and not treat that answer as trustworthy. A provider outage
never becomes a 500: `POST /api/v1/query` returns 200 with `abstained:true`,
empty `citations`, `confidence:0.0` and an honest abstention message. Unknown
`doc_ids` filters abstain the same way.

## Evaluation

Evaluation executes the committed 48-case golden set (`data/eval/golden.jsonl`,
or `<data_dir>/eval/golden.jsonl` when present) through the same graph the query
endpoint uses. `POST /run` **returns 202 immediately**; the work continues in a
background `asyncio.Task`. Poll `GET /runs/{run_id}` until `status` is
`complete` or `failed` (`frontend.api_client.NexoraClient.wait_for_eval` does
this for the UI).

| Field | Type | Notes |
| --- | --- | --- |
| `EvalRunRequest.name` | `str?` | Human-readable label (default `"golden"`). |
| `EvalRunRequest.limit` | `int?` | Evaluate at most N cases (≥1). |
| `EvalRunRequest.concurrency` | `int?` | `1`, `2` or `4` (default `1`); anything else → 422. |

**409 rule:** only one evaluation may run per application at a time. Starting a
second run while one is `running` returns `409` with
`{"error":{"code":"http_error","message":"an evaluation run is already in progress",...}}`.
A `failed` or `complete` job releases the lock immediately.

**Job-registry semantics:** jobs live in `app.state.nexora.eval_jobs` (a plain
dict, initialised lazily) guarded by an `asyncio.Lock` for admission. The last
10 jobs are kept in memory; older ones are still readable from the SQLite
`eval_runs` table. A completed job keeps returning `status:"complete"` from the
registry (not only from storage). `GET /runs` merges in-flight jobs at the
front with `status:"running"` and `metrics:{}` so the UI can show progress;
persisted rows carry no `status` field (`EvalRun.from_dict` ignores it).

**In-flight jobs are not persisted.** Only successfully completed runs are
written to the SQLite `eval_runs` table; running (and failed) jobs exist only in
the in-memory registry. A restart while a run is still `running` discards that
job: its `run_id` can no longer be polled and no result will appear in history.
Clients should re-POST `/api/v1/evaluation/run` after a restart instead of
polling the lost id; previously completed runs remain readable from `/runs` and
`/runs/{run_id}`.

```jsonc
// POST /api/v1/evaluation/run  { "name": "smoke", "limit": 8 }
// → 202
{"run_id":"eval_20261124T152346_cde1f5f3","status":"running",
 "started_at":"2026-11-24T15:23:46.743594+00:00"}

// GET /api/v1/evaluation/runs/eval_20261124T152346_cde1f5f3  (while running)
{"run_id":"eval_...","status":"running","name":"smoke",
 "dataset":"E:\\Projects\\Nexora\\data\\eval\\golden.jsonl","cases":8,
 "created_at":"2026-...","duration_ms":0.0,"metrics":{},"per_item":[],
 "error":null}

// GET /api/v1/evaluation/runs/eval_20261124T152346_cde1f5f3  (complete)
{"run_id":"eval_...","status":"complete","name":"smoke", ...,
 "duration_ms":2426.75,
 "metrics":{"cases":8,"recall@k":0.9045,"mrr":0.6431,
            "abstention_accuracy":0.6458,"latency_p50_ms":17.6},
 "per_item":[{"id":"q001","pass":true, ...}],
 "error":null}
// status may instead be "failed", in which case `error` is
// "RuntimeError: ..." and `metrics`/`per_item` may be empty.

// GET /api/v1/evaluation/runs
{"items":[{"run_id":"eval_...","name":"smoke","dataset":"...","cases":8,
  "created_at":"2026-...","duration_ms":2426.75,
  "metrics":{...},"status":"running"}]}

// GET /api/v1/evaluation/dataset
{"path":".../data/eval/golden.jsonl","cases":48,
 "by_difficulty":{"easy":12,"medium":14,"hard":22},
 "by_tag":{"security":19,...},"by_document":{"security-runbook.md":15,...},
 "ids_sample":["q001","q002", ...]}

// GET /api/v1/evaluation/metrics/definitions
{"definitions":{"recall@k":{"description":"Fraction of relevant chunks ...",
 "retrieval_level":true},"faithfulness":{"description":"Verified-quote ratio ...",
 "retrieval_level":false}, ...}}
```

`metrics` values are the aggregations from `nexora.evaluation.metrics`: the
nine per-case means plus `n_<metric>` counts, `abstention_accuracy`,
`latency_p50_ms` and `latency_p95_ms`. Retrieval-level metrics are `None` when
traces do not persist the ranking. A missing golden file makes `/dataset`
return **404** with a message naming the expected path (never a 500).

## Error envelope

Every non-2xx body (including FastAPI validation, 404, 413, 415, 429 and
unexpected errors) is exactly:

```json
{"error":{"code":"validation_error","message":"Request validation failed",
          "details":{"errors":[{"loc":["body","query"],"msg":"...","type":"..."}]}}}
```

`details` is always an object; for a 500 it contains `{"request_id":"..."}`.
Internal exception messages, stack traces, query text and file contents are
**never** returned to the client — they are logged server-side with the request id.
`NexoraError` subclasses keep their stable codes (`not_found`,
`unsupported_file`, `payload_too_large`, `ingestion_error`, `rate_limited`,
`validation_error`, `provider_unavailable`, `internal_error`).

## Security posture

* **Authentication:** none in v1 (single-user local deployment). An optional
  `Authorization: Bearer …` header from the UI is for reverse proxies only.
* **Request correlation:** every request generates or accepts `X-Request-ID`
  (echoed on the response) and reports `X-Process-Time-Ms`. Logs are structured
  and never contain query text or document contents at INFO.
* **Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, plus a strict CSP on every path **except**
  `/docs`, `/redoc` and `/openapi.json` (Swagger UI needs its own assets).
* **CORS:** `NEXORA_CORS_ORIGINS` (default `http://localhost:8501`), all methods
  and headers; credentials are not allowed.
* **Rate limiting:** a per-hashed-IP token bucket applies to
  `POST /api/v1/query` and `POST /api/v1/documents` only. Capacity is
  `NEXORA_RATE_LIMIT_BURST`, refill `NEXORA_RATE_LIMIT_PER_MINUTE / 60` per second;
  exhaustion returns 429 with `Retry-After` (seconds). `environment=test` uses a
  deliberately huge bucket for deterministic tests. Raw client IPs are hashed
  and never logged.
* **Body size:** requests above `NEXORA_MAX_UPLOAD_MB` (default 25 MiB) plus a
  1 MiB multipart margin are rejected with 413 before the body is parsed; when
  `Content-Length` is absent the body is counted with a bounded buffer.

## Upload constraints

* Allowed extensions: `NEXORA_ALLOWED_EXTENSIONS`, default
  `.pdf,.docx,.txt,.md,.html,.htm`. Extension is checked after filename
  sanitization (basename only, controls stripped).
* Content sniffing (magic bytes) must agree with the extension: PDF starts with
  `%PDF-`, DOCX must be a Word ZIP archive, TXT/MD must be valid UTF-8 text,
  HTML must contain a document tag. Other archives are rejected.
* Empty files → 422; wrong extension or magic-byte mismatch → 415;
  oversized files → 413; loader failures → 422 (`ingestion_error`).
* Files with an identical SHA-256 digest are deduplicated: the second upload
  returns **200** with `dedupe:true` and the stored `document`, with no new
  chunks.
* Uploads are streamed to a temporary file, validated, copied under
  `settings.uploads_dir`, indexed in Chroma + BM25, then the temporary file is
  always removed.

## curl examples

```bash
# Health (cheap: no model loading, no LLM call)
curl -s http://127.0.0.1:8000/health

# Upload a document with tags
curl -s -X POST http://127.0.0.1:8000/api/v1/documents \
  -F 'file=@policy.txt;type=text/plain' -F 'tags=policy,hr'

# Ask a grounded question
curl -s -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is the refund window?","top_k":6,"doc_ids":null,"stream":false}'

# Inspect traces and system diagnostics
curl -s 'http://127.0.0.1:8000/api/v1/traces?limit=20'
curl -s http://127.0.0.1:8000/api/v1/system/info
curl -s http://127.0.0.1:8000/api/v1/system/stats

# Start an evaluation (202, background task) and poll it to completion
curl -s -X POST http://127.0.0.1:8000/api/v1/evaluation/run \
  -H 'Content-Type: application/json' -d '{"name":"smoke","limit":8}'
curl -s http://127.0.0.1:8000/api/v1/evaluation/runs/eval_20261124T152346_cde1f5f3
curl -s http://127.0.0.1:8000/api/v1/evaluation/runs
curl -s http://127.0.0.1:8000/api/v1/evaluation/dataset
curl -s http://127.0.0.1:8000/api/v1/evaluation/metrics/definitions
```
