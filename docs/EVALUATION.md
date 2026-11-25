# Nexora evaluation harness

Stage 8 adds a golden-set evaluation engine: a strict JSONL loader, pure metrics,
an async runner that drives the real agentic graph, an offline CLI and a SQLite
-backed report trail. This document is the reviewer's guide to what the numbers
mean — and, importantly, what they **cannot** mean yet.

---

## 1. Golden set coverage

`data/eval/golden.jsonl` has **48** cases derived from the five fictional demo
documents by `scripts/build_golden.py` (see `docs/CORPUS.md`). Every field in a
case is validated by `GoldenCase`: `id`, `query`, `relevant_chunk_ids`,
`relevant_doc_filenames`, `expected_answer`, `must_cite_doc_ids`,
`must_cite_filenames`, `expected_abstain`, `answerable`, `difficulty`, `tags`,
`anchor`, `notes`. Unknown future keys are ignored.

| Slice | Count |
| --- | ---: |
| Easy / medium / hard | 12 / 14 / 22 |
| Answerable / expected abstention | 44 / 4 |
| Cases per document | runbook 15, handbook 13, spec 10, FAQ 10, API ref 7 |
| Distinct tags | 18 (security 19, paraphrase 12, policy 8, product 8, ...) |
| Chunk references / distinct chunks | 61 / 23 |

`DatasetStats.from_cases()` produces those counts; `filter_cases()` selects by
tag (OR semantics), difficulty, id and a final limit while preserving file order.

### Golden id resolution: manifest and live corpus

`build_golden.py` derives chunk ids with deterministic doc ids such as
`doc_sample_bf5135cb74ac8f7f::c0000`. Real demos, uploads and API/UI ingests
assign random doc ids, so the builder now also writes
`data/eval/manifest.json`:

```json
{"version": 1, "chunk_size": 800, "chunk_overlap": 120,
 "documents": {"doc_sample_<hash>": {"filename": "employee-handbook.pdf", "chunks": 8}}}
```

There is deliberately no `generated_at` field: rebuilds are byte-stable. The
committed golden JSONL is byte-identical when regenerated with an unchanged
chunker.

`nexora.evaluation.resolution.ChunkIdResolver` rewrites each golden id as
follows:

1. Split `<golden_doc_id>::cNNNN` and look up `filename` in the manifest.
2. Find live documents with that filename via `repo.list_documents()`; prefer
   `status == "ready"`, and when several match choose the one with the most
   chunks and record a warning.
3. Rewrite to `<live_doc_id>::cNNNN` (the chunk index is unchanged). When the
   repository exposes `get_chunks_by_ids()`, the mapped id is additionally
   checked for existence.

A missing manifest falls back to identity mapping for legacy, self-seeded
corpora and sets `manifest_available=False`; existence checking still applies,
so a mismatched corpus is detected there too. `resolve_ratio(cases)` reports
case-level coverage (all ids of a case resolve or the case does not count).

**`None` vs `0.0` for unresolved ids.** If *any* relevant chunk id of a case
cannot be resolved, that case's `recall@k`, `mrr`, `ndcg@k` and
`citation_precision` are `None` — excluded from the aggregate mean, with a
lower `n_<metric>` — never `0.0`. A warning names the case and the ids. If
*every* case is unresolved, the report gains a warning starting
`RETRIEVAL IDS UNRESOLVED` that explains the doc-id mismatch and points at
`scripts/build_golden.py`; the CLI prints a loud banner and exits non-zero.
`--allow-unresolved` deliberately downgrades that wholesale failure to a
warning.

---

## 2. Metrics and their formulas

All functions in `nexora.evaluation.metrics` are pure and deterministic. They
take plain lists/dicts/models, never touch I/O, and return floats in `[0, 1]`.
**An empty ground truth, an unavailable trace or an unresolved golden chunk id
yields `None`, not `0.0`.** `aggregate()` skips `None` values and emits an
`n_<metric>` count for every metric, so a reviewer can see how many cases
actually contributed.

Let `i` be a zero-based rank (`r = i + 1`):

| Metric | Formula | `None` when |
| --- | --- | --- |
| `recall@k` | `|relevant ∩ retrieved[:k]| / |relevant|` | ground-truth chunk list empty |
| `mrr` | `1 / r` of the first retrieved relevant chunk, else `0` | ground-truth chunk list empty |
| `ndcg@k` | `DCG@k / IDCG@k`, binary gain `1 / log2(i + 2)` | ground-truth chunk list empty |
| `citation_precision` | `|cited_chunks ∩ relevant_chunks| / |cited_chunks|` | answer emitted no citations |
| `citation_recall` | `|cited_files ∩ must_cite_files| / |must_cite_files|` | no must-cite file |
| `faithfulness` | `ValidationResult.quote_match_ratio` (clamped) | never `None` (`0.0` if missing) |
| `answer_similarity` | `0.75 * unigram-F1 + 0.25 * bigram-F1` of lowercase content tokens (stopwords dropped) | never `None` |
| `answer_contains_expected` | normalized substring, else content-token multiset containment | never `None` |
| `abstention_correct` | `expected_abstain == actual_abstained` | never `None` |
| `semantic_similarity` | `max(0, cosine(embed(expected), embed(actual)))`, clamped to `[0, 1]` | empty answer, missing/failing embedder |
| `answer_containment` | `\|expected_tokens ∩ actual_tokens\| / \|expected_tokens\|` (multiset, one-directional, stopwords removed) | never `None` (`0.0` for no expected tokens) |
| `numeric_agreement` | boolean number/date sanity check (rules below) | expected answer has no numbers |

`aggregate()` additionally reports `cases`, `answered`, `abstained`, `errors`,
nearest-rank `latency_p50_ms` / `latency_p95_ms`, and `abstention_accuracy`
(the mean of `abstention_correct`). All floats are rounded to 4 decimals.
`per_case_report()` scores retrieval at `k = 6` (the default
`settings.final_top_k`); metrics stay settings-free, so a non-default `final_top_k`
does not change this fixed k. Errored cases have `abstention_correct = None`
instead of being silently credited with a decision they never made.

**Per-case verdict.** `per_case_report()` marks a case `pass` when abstention
matches the label; for answerable cases it also requires `answer_similarity >=
0.50`, `faithfulness >= 0.50` and full required-citation coverage. Retrieval
metrics never affect the verdict when they are unavailable. The row carries the
answer, citations, retrieved ids, every metric, a human-readable `reason`, the
`checks` map and the latency.

### What answer_similarity is *not*

It is a **lexical proxy, not semantic truth**: identical wording scores `1.0`,
disjoint words score `0.0`, and a correct paraphrase with different vocabulary
scores low. It rewards number/date precision (useful for this corpus) but must
never be read as a factuality judgement. `answer_contains_expected` is a second,
stricter lexical signal; neither substitutes for human review. The lexical
function and its `0.50` verdict gate are **retained unchanged** so results stay
comparable with the recorded mock and real-provider baselines.

### Added diagnostic answer metrics

Three metrics complement the lexical proxy; all are written into every
`per_case_report()` row and averaged by `aggregate()` with `n_<metric>` counts.
They are **diagnostic only** — they do not change `pass` — so older and newer
reports remain comparable.

* `answer_containment(expected, actual)` =
  `|expected_tokens ∩ actual_tokens| / |expected_tokens|` after the same
  NFKD/casefold/stopword tokenization as token-F1, using multiset intersection.
  It is one-directional: extra words in a verbose answer are free. `0.0` when
  the expected answer has no content tokens; never `None`.
* `semantic_answer_similarity(expected, actual, embedder)` =
  `max(0, cosine(embed(expected), embed(actual)))`, clamped to `[0, 1]`; the
  batch form `semantic_answer_similarity_batch(pairs, embedder)` embeds each
  distinct text once per batch. Both accept **any** object exposing
  `embed_query(text) -> list[float]` (the existing `Embedder` protocol), so
  tests inject a deterministic fake. `None` for empty inputs, a missing method,
  or an embedder error. The runner passes the embedder it already owns —
  `AppState.embedder` / `graph.nodes.retriever.embedder`, otherwise the cached
  `get_embedder(settings)` instance — resolves it **once per run** and never
  constructs a second model instance. If no embedder is usable the run
  continues with `semantic_similarity = None` and `n_semantic_similarity = 0`.
* `numeric_agreement(expected, actual)` is a conservative sanity check, not a
  proof: extract `(number, unit)` facts (integers, decimals, percentages, month
  name + day number; citation markers and chunk ids are ignored). Return
  `False` when the answer asserts a different number **in the same unit**
  (`30 days` vs `90 days`, `June 5` vs `June 6` or `5 July`), otherwise `True`
  only when every expected fact appears; `None` when the expected answer has no
  numbers. Extra numbers with a different unit are not contradictions, but a
  verbose answer that mentions another number *in the same unit* will be
  flagged — a deliberate conservative bias.

**Honest limitation of embedding similarity.** Cosine distance rewards topical
overlap, not factual correctness: a fluent answer about the right policy with a
wrong number can score high, and the absolute scale depends on the configured
backend (deterministic `hash` in the offline CLI, dense `BAAI/bge-small-en-v1.5`
in a neural run). That is why `numeric_agreement`, `faithfulness` (verified
quotes) and the two citation metrics remain in the report. None of these
signals proves a fact on its own; human review is still required.

---

## 3. Running it

From the repository root, using only the project venv (no network is needed with
the mock provider):

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --limit 48
```

Useful variants:

```powershell
# Machine-readable stdout (human report goes nowhere; progress suppressed by --quiet)
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --json --quiet --limit 48

# Slice by tag/difficulty, two cases in flight, force an explicit re-seed
.\.venv\Scripts\python.exe scripts/run_eval.py --tag security --difficulty hard --concurrency 2 --seed-demo

# Gate a build on a measured metric (unavailable metrics cannot pass a >0 gate)
.\.venv\Scripts\python.exe scripts/run_eval.py --fail-metric faithfulness --fail-under 0.7

# Evaluate the corpus seeded by make demo / seed_demo.py (sets NEXORA_DATA_DIR)
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --limit 48 --data-dir data

# Only for a deliberate diagnostic run with unresolvable golden ids
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --allow-unresolved
```

`--dataset`, `--data-dir`, `--limit`, `--tag`, `--difficulty`, `--name`,
`--json`, `--quiet`, `--concurrency`, `--provider`, `--seed-demo`,
`--fail-under`, `--fail-metric` and `--allow-unresolved` are all documented by
`--help`. `--data-dir` resolves relative paths from the repository root and
restores the previous `NEXORA_DATA_DIR` afterwards, matching
`run_ablation.py`/`seed_demo.py` parity. The CLI builds settings, the SQLite
repository, the index stack and the graph itself. An empty repository is seeded
from `data/samples/` using `build_golden.ingest_corpus()`. A repository seeded
by `seed_demo.py` (random doc ids) works just as well: golden ids are resolved
to the live corpus by filename via the manifest. Unless
`NEXORA_EMBEDDING_BACKEND` is already set, the CLI forces `hash` embeddings:
the golden set was derived that way and the run then needs neither model
downloads nor a network connection.

Output shape: progress lines, then the resolution block printed **before** the
metrics table (`manifest: yes · cases resolved 48/48 · unresolved ids: 0`) with
one `WARNING` line per diagnostic, an ASCII metrics table (`value` / `n`
columns), a per-difficulty slice table, the five worst cases with their failure
reason, and the report path. In `--json` / `--quiet` modes the block goes to
stderr so stdout stays machine-readable. Every run also writes
`reports/eval_<timestamp>.json` and one `eval_runs` SQLite row via
`repo.save_eval_run()`. `reports/` is gitignored. The JSON report and the
`EvalReport` object now carry two extra fields:

* `warnings: list[str]` — resolution and ambiguity diagnostics;
* `retrieval_resolution: dict` with `manifest_available`, `cases_resolved`,
  `cases_total` and `unresolved_chunk_ids`.

The per-item rows also carry `retrieval_ids_resolved`.

`concurrency=1` is the default: free-tier providers have tight per-minute
quotas and sequential execution keeps ordering and latency comparisons stable.
`2` and `4` use an `asyncio.Semaphore`; rows are still returned in dataset order.

---

## 4. Measured baseline (this session)

Command: `scripts/run_eval.py --provider mock --limit 48`, offline hash
embedder, mock provider, 48/48 cases, 0 case errors. Run id
`eval_20261124T145837002933Z_cb14393d`, duration 2426.7545 ms.

| Metric | Value | n |
| --- | ---: | ---: |
| recall@k (fixed k=6) | 0.9045 | 48 |
| mrr | 0.6431 | 48 |
| ndcg@k (fixed k=6) | 0.7026 | 48 |
| citation_precision | 0.3226 | 31 |
| citation_recall | 0.5625 | 48 |
| faithfulness | 0.8021 | 48 |
| answer_similarity | 0.1820 | 48 |
| abstention_correct / abstention_accuracy | 0.6458 | 48 |
| answer_contains_expected | 0.2500 | 48 |

Counts: 31 answered, 17 abstained, 0 errors. The previous baseline had the
three retrieval metrics unavailable; the trace now persists the ranking, so
they are populated. The same three retrieval numbers are reproduced when the
corpus is seeded with `scripts/seed_demo.py` (random doc ids) and evaluated with
`--data-dir`: the resolver reports `manifest: yes · cases resolved 48/48 ·
unresolved ids: 0`. See `docs/RESULTS.md` for the full measurement study,
including the model-free dense/sparse/hybrid ablation.

| Difficulty | Cases | pass | abstained | mean similarity | abstention accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| easy | 12 | 0 | 4 | 0.2115 | 0.6667 |
| medium | 14 | 0 | 6 | 0.1356 | 0.5714 |
| hard | 22 | 2 | 7 | 0.1955 | 0.6818 |

These are honest baseline numbers for the *current* graph + deterministic mock
provider, not target scores. The mock's extractive answers ("Based on the
retrieved evidence: ...") share few tokens with the human-written golden
sentences, which is why lexical similarity is low even where the right fact is
quoted (faithfulness 0.8021).

### Post-hoc recomputation of the new metrics (not a new baseline)

The numbers above were **not** re-measured by generating new answers. The new
metrics were computed afterwards from the already-persisted per-case rows of
the reported real-provider report
(`reports/eval_20261124T211902971964Z.json`, gitignored), using the locally
cached `BAAI/bge-small-en-v1.5` embedder offline. Lexical F1 matches the
recorded `0.3826` exactly, confirming the rows are the same ones.

| Slice | Cases | lexical F1 | containment | semantic (BGE) | numeric True |
| --- | ---: | ---: | ---: | ---: | ---: |
| All cases | 48 | 0.3826 | 0.6767 | 0.7450 | 23/35 (13 had no numbers) |
| Audited `other` cases (correct but lexical-only failures) | 15 | 0.3765 | 0.9449 | 0.8138 | 12/13 (2 had no numbers) |
| Lowest-F1 5 of those correct-but-verbose cases | 5 | 0.2805 | 0.9359 | 0.7716 | 2/3 (2 had no numbers) |
| 5 incorrect unexpected-abstention cases | 5 | 0.0000 | 0.0000 | 0.4204 | 0/5 |

The 15 `other` ids and the five incorrect ids (`q006`, `q007`, `q012`, `q016`,
`q019`) come from the audit in `docs/RESULTS_LLM.md`. These are diagnostic
observations on existing artifacts, not a claim that the model improved.

### Why the retrieval metrics are now available

`QueryResponse` still deliberately carries no retrieved chunk list; the runner
reads `repo.get_trace(response.trace_id)` and the graph's in-memory trace store.
`graph/workflow.py::NexoraGraph.answer` now adds an additive
`graph_trace['retrieval']` envelope containing `retrieved_chunk_ids` (the full
final ranking), a compact top-10 `retrieved` preview, dense/sparse candidate
ids, relevance scores, rewrites, `evidence_sufficient`, provider and model. The
JSON trace file carries the same envelope. The API's node→span `graph` map is
untouched.

The runner prefers `retrieval['retrieved_chunk_ids']`, and still understands
older traces with `retrieved`, `retrieved_chunks`, `retrieved_chunk_ids` or a
span attribute with `chunk_ids`; tests cover both paths. Citations are never
promoted to a ranking: they are a validated subset and would inflate recall.
Traces that genuinely lack a ranking (e.g. a stub graph in a unit test) still
yield `None` with `n_* = 0` rather than invented ids. See `docs/RESULTS.md` for
the measured retrieval study.

---

## 5. Interpretation and limitations

* **Abstention accuracy** is agreement with the four golden "must abstain"
  cases and the 44 answerable ones. Overall 0.6458 is dragged down by *false*
  abstentions: the mock graph abstained on 17 cases but only 4 should abstain.
  A high faithfulness alongside a low abstention accuracy means "when it
  answers, quotes verify — but it declines too often". Read the two together.
* **Citation precision 0.3226 over 31 citing cases** counts only cases that
  emitted citations; the 17 abstaining cases emit none and are excluded from
  that mean (hence `n_citation_precision = 31`). `citation_recall` covers all
  48 cases because every golden case names at least one must-cite file.
* **Chunk-id drift:** golden `relevant_chunk_ids` were resolved from the real
  chunker with deterministic doc ids. Any change to chunk size/overlap,
  tokenizer, loaders or section splitting changes those ids. **Re-run
  `scripts/build_golden.py` (and `tests/test_golden_dataset.py`) after any
  chunker change**; otherwise retrieval scores would compare unrelated ids.
  Ingestion for evaluation must use `build_golden.ingest_corpus()` so doc ids
  stay `doc_sample_<hash>`.
* **Retrieval metrics are now real.** The graph persists the final ordered
  ranking in `graph_trace['retrieval']`, so `recall@k` / `mrr` / `ndcg@k` have
  `n = 48` on a full golden run; they are no longer `None`. They still describe
  *ranking*, not correctness of the generated answer. The measured comparison
  of dense / sparse / hybrid retrieval (real BGE and hash backends) is in
  `docs/RESULTS.md`.
* With the default `--fail-metric recall@k --fail-under 0.0`, an unavailable
  metric is treated as "gate not configured" and the CLI exits 0 with a
  warning. With `--fail-under > 0`, an unavailable metric is a failure: a
  missing measurement cannot satisfy a threshold. Now that the metric usually
  resolves, the default gate checks the measured value; a stale trace without
  a ranking still cannot satisfy a positive threshold.
* `--seed-demo` only seeds a clean repository (the ingestion service dedupes by
  SHA-256); it is a no-op with an explanatory note on an already-populated DB.
* The mock-provider end-to-end numbers validate the harness and trace plumbing,
  **not answer quality**. A real answer-quality baseline needs the user's own
  free Gemini/OpenRouter key; see `docs/RESULTS.md` for the exact command.

---

## 6. API wiring reference (for the follow-up stage)

```python
EvaluationRunner(graph, repo, settings, *, dataset_path=None,
                 reports_dir=None, concurrency=1)

await runner.run(cases, *, name=None, persist=True,
                 on_progress=None, concurrency=None) -> EvalReport

await runner.run_from_file(path, *, name=None, persist=True, on_progress=None,
                           concurrency=None, tags=None, difficulties=None,
                           limit=None, ids=None) -> EvalReport
```

`EvalReport` fields: `run_id`, `name`, `dataset`, `cases`, `started_at`,
`duration_ms`, `metrics`, `per_item`, `config`. `config` is
`settings.redacted()` plus dataset path, concurrency, case count and the number
of cases with retrieval metrics available. `runner.last_report_path` gives the
JSON file written for the last run. `EvaluationError` is raised for bad
datasets/concurrency; per-case graph exceptions are recorded in `per_item` and
never abort a run.

---

## 7. Contamination and quota

Every report carries three additive fields derived from the per-case records the
runner already stores (the `provider` recorded in the case's trace and the
response's `degraded` flag — no extra queries):

| Field | Meaning |
| --- | --- |
| `provider_mix` | Count of cases by the provider that actually **executed** the case (`unknown` when the trace has none) |
| `contaminated` | `true` when a **real** requested provider had any case executed by `mock` — answer, abstention or degraded fallback — or any non-mock degraded abstention; mock-only runs are never contaminated |
| `contamination_reason` | `None`, or a semicolon-joined list naming affected ids and their kind, e.g. `1 case(s) executed by mock: q047 (mock abstention); 2 degraded abstentions (provider outage/rate limit): q022, q048` |

A mock abstention with `degraded=False` still contaminates a real-provider run:
the verdict is based on **who executed the case**, not on whether the result was
an answer or on the honesty flag. This was the q047 hole in the held
pre-hardening run (`provider_mix {'gemini': 47, 'mock': 1}` but
`contaminated=False` under the old rule).

A contaminated run also gets a `CONTAMINATED RUN` entry in `warnings`; the human
CLI prints a delimited banner above the table and the `--json` summary includes
all three fields. **A contaminated run's metrics must never be presented as
model quality** — they describe a mixture of providers and outages. In a CI gate,
pass `--fail-on-contamination` (default off) to exit non-zero *after* the report
has been written; the same run without the flag still exits 0 unless another
gate fails, which keeps offline mock plumbing checks usable.

For quota-friendly retries, `--retry-degraded N` (default 0) re-asks a degraded
case up to N times, waiting `--retry-delay SECONDS` (default 20) between
attempts. The runner holds the retry loop and an injectable sleeper; the LLM
router is untouched. Traces record the degraded fallback but not the underlying
error class, so **any** degraded case is eligible — deterministic failures such
as an invalid model or rejected key never enter the degraded state, so they are
not retried. Each retried row carries `retry_attempts`; if the last attempt is
still degraded the run remains contaminated.

Retries create more traces than cases (48 cases may leave 55 traces), so trace
and case must never be paired by position. Every per-case row now carries a
`trace_id` field pointing at the **final attempt's** trace; earlier attempts stay
on disk for audit. Analysis should resolve one trace per case by that id (or by
query key), never by array index. The router also sets
`response.raw['reason']` on degraded answers (`rate_limited_local` versus
`all providers failed`); see `docs/LLM_PROVIDERS.md`.

`scripts/merge_eval.py` refuses to combine reports from different answer
implementations. Compatibility is based on `config.answer_source_fingerprint`,
a SHA-256 over paths and bytes of `src/nexora/{graph,validation,retrieval,llm,
ingestion}/**` and `src/nexora/config.py` (eval scripts, docs and `.env` are
excluded). A change to `graph/prompts.py` changes it; a change to
`scripts/run_eval.py` does not. Merging requires every input to carry the same
fingerprint as the current tree. A git revision, if present, is **informational**
and never used for answer compatibility: tooling commits must not invalidate
otherwise identical answer rows.
