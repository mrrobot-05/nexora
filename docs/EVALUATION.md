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

---

## 2. Metrics and their formulas

All functions in `nexora.evaluation.metrics` are pure and deterministic. They
take plain lists/dicts/models, never touch I/O, and return floats in `[0, 1]`.
**An empty ground truth or an unavailable trace yields `None`, not `0.0`.**
`aggregate()` skips `None` values and emits an `n_<metric>` count for every
metric, so a reviewer can see how many cases actually contributed.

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
stricter lexical signal; neither substitutes for human review.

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
```

`--dataset`, `--limit`, `--tag`, `--difficulty`, `--name`, `--json`, `--quiet`,
`--concurrency`, `--provider`, `--seed-demo`, `--fail-under`, `--fail-metric`
are all documented by `--help`. The CLI builds settings, the SQLite repository,
the index stack and the graph itself. An empty repository is seeded from
`data/samples/` using `build_golden.ingest_corpus()`, which preserves the
deterministic golden doc/chunk ids; `scripts/seed_demo.py` is a stage-9 stub, so
the ingestion is done inline here. Unless `NEXORA_EMBEDDING_BACKEND` is already
set, the CLI forces `hash` embeddings: the golden set was derived that way and
the run then needs neither model downloads nor a network connection.

Output shape: progress lines, an ASCII metrics table (`value` / `n` columns),
a per-difficulty slice table, the five worst cases with their failure reason,
and the report path. Every run also writes `reports/eval_<timestamp>.json` and
one `eval_runs` SQLite row via `repo.save_eval_run()`. `reports/` is gitignored.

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
they are populated. See `docs/RESULTS.md` for the full measurement study,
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
