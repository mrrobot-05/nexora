# Nexora FAQ

Technical questions a reviewer might ask, with short answers and a pointer to the code or
document that owns the detail. Numbers quoted here come from `docs/RESULTS.md` and the
reports in `reports/`.

### Why RRF and not weighted score fusion?

Chroma cosine similarity lives in `[0, 1]` while BM25 scores are unbounded and often
negative, and both distributions shift with corpus size and term frequency. Min-max or
z-score normalization would make the ranking depend on whichever candidate happens to be
extreme in a given query. Reciprocal Rank Fusion uses only 1-based ranks —
`sum(1 / (60 + rank))` — so it needs no calibration and is deterministic. The trade-off is
real: a strong single-leg hit can be diluted, and in the measured ablation the better
single leg had a higher MRR in 12 of 44 BGE cases. See `docs/RETRIEVAL.md` and ADR-002 in
`docs/DECISIONS.md`.

### Why local embeddings?

They keep the system free, CPU-only and usable offline: `BAAI/bge-small-en-v1.5` is a
384-dimensional model cached locally (128.3 MB here), and no embedding API call is needed.
`NEXORA_EMBEDDING_BACKEND=hash` provides a deterministic signed-feature-hashing fallback
with no download at all. The cost is quality on paraphrases — the measured hybrid
recall@1 is 0.5799 with BGE versus 0.4010 with hash. See `src/nexora/indexing/embeddings.py`
and ADR-003.

### How do you stop hallucinations?

Three mechanisms, not one. First, the graph grades evidence and can rewrite the query and
retrieve again when the best grade is below 0.45; with no sufficient evidence it abstains.
Second, every `[n]` marker must resolve to a retrieved passage and the following quote
must verify against that cited chunk, first by exact normalized containment and then by
token containment/bigram Jaccard at 0.8. Third, sentences without a verified citation count
as unsupported, and an unsupported-claim ratio above 0.30 forces abstention. See
`src/nexora/validation/citations.py`, `src/nexora/validation/policy.py` and
`docs/WORKFLOW.md` §6.

### What happens when every provider is rate-limited?

`LLMRouter` records a cooldown for a rate-limited provider, skips it, and tries the next
entry in `llm_primary → llm_fallback`. `mock` is forced to the end of the chain and makes no
HTTP call, so it is always available; if real providers failed, its response is flagged
`raw["degraded"] = True` and a warning is logged. Auth failures mark a provider unhealthy
for the process, and a per-provider concurrency semaphore bounds parallel calls. The
per-hashed-IP token bucket (capacity 10, refill 0.5/s by default) is an **inbound** API
control on query and upload endpoints and returns 429 with `Retry-After`; see
`src/nexora/llm/registry.py`, `src/nexora/api/deps.py` and `docs/API.md`.

### Why not just a vector DB?

The measured ablation does not support that: with real BGE embeddings BM25 beats dense on
MRR (0.6980 vs 0.6834) and recall@10 (0.9653 vs 0.9583), and hybrid beats both on mean MRR
(0.7658). A vector-only index would also lose the exact lexical matching that keyword-heavy
policy questions need. Chroma is used for dense vectors, BM25 for sparse tokens, and SQLite
for metadata; the two indexes are derived artifacts that can be rebuilt from SQLite. See
`docs/RESULTS.md` and `docs/RETRIEVAL.md`.

### How do you keep citations honest?

A marker is resolved to passage `n` of the rendered context, and the extracted quote is
checked **only** against that passage's chunk, which prevents borrowing a quote from
passage 2 while citing passage 1. Quotes with fewer than six content tokens must match
exactly; longer ones can match by token-set containment or bigram Jaccard. `finalize`
drops citations whose chunk is not in the retrieved set and renumbers markers to contiguous
`1..n` in answer order. See `src/nexora/validation/citations.py` and `docs/VALIDATION.md`.

### What does the agentic loop actually decide?

The `grade` node decides whether evidence is sufficient (best grade ≥ 0.45 with a
corroborating second chunk, or a single passage under a `doc_ids` filter). If it is not and
the best grade is below 0.45 with loops remaining, `rewrite` reformulates the query and
retrieval runs again; with the default budget of two retrieval passes that means at most
one rewrite. The `validate_citations` node makes the second decision: a citation problem
with repair budget remaining goes to `repair` and then back to `validate_citations`;
injection, errors or failed validation go to `abstain`. See `docs/WORKFLOW.md` §§3–5 and
`src/nexora/graph/workflow.py`.

### How would you scale to 10k documents?

The current design keeps SQLite as the source of truth and rebuilds both indexes from it
when drift is detected, so reindexing is already possible at larger scale; BM25 persistence
stores corpus text rather than internal objects. The honest answer is that no 10k benchmark
was run here — all measured numbers are on 5 documents and 30 chunks. A real scaling step
would replace local Chroma with a service or a sharded index, batch ingestion and embedder
calls, and measure recall/latency at each step; the RRF fusion itself is pure and cheap
(1.18 ms over the 48-query ablation). See `docs/RETRIEVAL.md` and `docs/RESULTS.md`.

### What is the biggest weakness of the evaluation?

`answer_similarity` is a lexical proxy (`0.75 * unigram-F1 + 0.25 * bigram-F1`), not a
semantic judgement, so a correct paraphrase with different vocabulary scores low. The
48 cases come from five fictional documents generated for this project, and the only
end-to-end run without a key uses the deterministic mock provider, which validates harness
plumbing rather than answer quality. In that mock run abstention accuracy is 0.6458,
dragged down by false abstentions (17 abstained, only 4 should); the measured real-provider
figures are in `docs/RESULTS_LLM.md`. See `docs/EVALUATION.md` §5 and `docs/RESULTS.md`.

### How do you handle a malicious PDF?

Extension, size (25 MB), filename and magic-byte checks happen at upload, before parsing;
the loader then extracts text that is treated as untrusted data. The same injection scanner
runs on the query and on retrieved passages, normalizing zero-width/bidi characters and
common homoglyphs before matching patterns for overrides, role hijacks, exfiltration, tool
abuse and markup spoofing. Every matched span is redacted before any prompt; a
medium/high finding in the query blocks it before grading, while passage findings
are redacted rather than abortive. A marker copied into an answer triggers one
repair, then abstention. Two honest gaps: sniffing
reads only the first 4 KB, and there is no OCR, so image-only payloads are not parsed. See
`docs/VALIDATION.md` and `src/nexora/validation/injection.py`.

### Why SQLite?

It stores documents, chunks, query logs and evaluation runs with explicit parameterized SQL
and no ORM, which keeps the schema small and debuggable; vectors and sparse postings live
in specialized artifacts instead. It is also the recovery source: the stack checks SQLite
against Chroma and BM25 at startup and rebuilds drifted indexes from stored chunk text.
See ADR-005 in `docs/DECISIONS.md` and `docs/RETRIEVAL.md`.

### What would you do with a paid budget?

A real Gemini answer-quality measurement now exists on 41/48 rows (see `docs/RESULTS_LLM.md`),
and the cross-encoder has been measured on CPU (`docs/RESULTS_RERANK.md`), so neither is an
unmeasured idea. With a paid budget, the next step would be a judge- or human-labeled
relevance baseline across more providers to replace the lexical proxy, plus OCR for scanned
documents and authentication with tenant isolation before any multi-user deployment. These
are options, not commitments. See `docs/RESULTS.md` and the limitations in `README.md`.

### How is this different from a naive RAG demo?

A naive demo embeds a query, fetches top-k and asks an LLM to answer. Here retrieval has two
legs fused by rank, the graph can reject weak evidence and retry with a rewritten query,
answers are accepted only if quotes verify against the cited chunk, and failures produce a
fixed abstention instead of a fabricated answer. The indexes are rebuildable and guarded by
embedding fingerprints, and the project includes an offline harness with measured retrieval
and evaluation numbers. See `docs/ARCHITECTURE.md`, `docs/WORKFLOW.md` and `docs/RESULTS.md`.

### Why Python and Streamlit rather than a JS stack?

One language keeps the pipeline, tests and evaluation harness in the same process and
dependency set; the UI is a thin HTTP client that never imports `nexora.*`. Streamlit was
chosen over a custom SPA so reviewers can launch it with `make ui` and get uploads, chat,
sources, traces and evaluation in one screen. The trade-off is that the UI depends on
Streamlit's internal `data-testid` hooks, which need re-checking after a major upgrade. See
ADR-001 and `docs/UI.md`.

### What does "fail closed" mean in practice?

It means the system prefers a refusal over an unverified answer: no retrieved evidence, an
unresolvable citation marker, a quote-match ratio below 0.50, an unsupported-claim ratio
above 0.30, a medium/high injection finding in the query, or a screening marker still
present after one repair all route to the `abstain` node. Passage findings are redacted,
not abortive. If both
retrieval legs fail, the retriever raises rather than inventing chunks; a chunk whose
metadata cannot be hydrated from SQLite is dropped. The abstention response has a fixed
message, empty citations and `confidence = 0.0`. See `docs/WORKFLOW.md` §6 and
`docs/VALIDATION.md`.

### Why is confidence capped at 0.95?

Because the score combines heuristic inputs — mean relevance (0.30), quote match (0.30),
citation coverage (0.20) and claim support (0.20) — and none of them is a calibrated
probability. The cap is a permanent acknowledgement that the system cannot claim certainty;
the UI shows the number as a meter, not as accuracy. See `docs/VALIDATION.md` and
`src/nexora/validation/policy.py`.
