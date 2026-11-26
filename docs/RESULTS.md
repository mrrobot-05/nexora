# Measured results (Stage 8)

The retrieval ablation and mock end-to-end numbers below were produced locally
on 2026-11-24 with the project venv (Python 3.12.14), the committed 48-case
golden set and the real chunker; the rerank and final merged sections report
later 2026-11-25/26 measurements. No values are estimated. Raw machine-readable
reports live in `reports/` (gitignored).

Commands:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend hash
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --limit 48
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers --rerank
```

Reranking is measured: `--rerank` runs the cross-encoder study reported in
[`docs/RESULTS_RERANK.md`](RESULTS_RERANK.md). All metrics below are means over
the 48 cases with a non-empty relevant set (`n_scored = 48` for every
configuration); cases with an empty ground truth are excluded rather than
scored zero.

---

## Retrieval quality (real BGE embeddings)

Backend `BAAI/bge-small-en-v1.5`, 384-d, document embeddings built by the real
`IngestionService` chunker; `reports/ablation_20261124T145749337505Z.json`
(generated locally, git-ignored).

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.4497 | 0.7951 | 0.8993 | 0.9583 | 0.6834 | 0.7497 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | **0.5799** | **0.8472** | **0.9010** | **0.9792** | **0.7658** | **0.8214** | 48 |

Recall@5 by difficulty (hybrid / dense / sparse): easy 0.9583 / 0.9583 /
0.9583; medium 0.8571 / 0.8571 / 0.7857; hard 0.8977 / 0.8939 / **0.9280**.
MRR by difficulty (hybrid / dense / sparse): easy 0.8611 / **0.9028** / 0.8542;
medium **0.6947** / 0.5258 / 0.6015; hard **0.7591** / 0.6641 / 0.6742.

Corpus: 5 documents, 30 chunks, mean 72.43 tokens/chunk. Wall time 17.696 s
(including first load of the local model and a full Chroma rebuild from SQLite);
in-study time 1046.44 ms total, of which dense embedding/query 1021.71 ms,
BM25 15.06 ms, RRF fusion 1.18 ms.

## Reranking (real BGE embeddings)

`--rerank` with the cached `cross-encoder/ms-marco-MiniLM-L-6-v2` was measured
over the same 48 cases; full method, per-difficulty and window study are in
[`docs/RESULTS_RERANK.md`](RESULTS_RERANK.md) (`reports/rerank_study_full.json`).

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid (RRF) | 0.5799 | 0.8472 | 0.9010 | 0.9792 | 0.7658 | 0.8214 | 48 |
| **hybrid+rerank** | **0.6128** | 0.8333 | **0.9340** | **0.9896** | **0.8012** | **0.8368** | 48 |

Deltas vs hybrid: recall@1 +0.0329, recall@3 **−0.0139**, recall@5 +0.0330,
recall@10 +0.0104, MRR +0.0354, nDCG@10 +0.0154. The rerank stage cost
31,257.99 ms over 48 queries (**651.2 ms/query**) in-study; controlled real-text
windows measured ~0.5–1.5 s/query. Recall@3 dips, and two cases regress at
recall@5 (q026 0.75 → 0.50, q043 1.0 → 0.0). The default stays
`NEXORA_ENABLE_RERANK=false`; the quality-first recommendation is opt-in with
`NEXORA_RERANK_TOP_N=20`.

## Hash fallback

Deterministic signed feature hashing, same 384 dimensions;
`reports/ablation_20261124T145814771427Z.json`.

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.3038 | 0.5938 | 0.7257 | 0.8767 | 0.5218 | 0.5942 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | 0.4010 | 0.7986 | 0.8628 | 0.9392 | 0.6431 | 0.7132 | 48 |

Recall@5 by difficulty (hybrid / dense / sparse): easy **1.0000** / 0.8333 /
0.9583; medium 0.7857 / 0.6429 / 0.7857; hard 0.8371 / 0.7197 / **0.9280**.
Wall time 2.808 s; in-study time 133.98 ms total (dense 118.79 ms, BM25 9.00 ms,
fusion 0.70 ms). Corpus identical to the BGE run.

BM25 numbers are identical in the two tables, as expected: it never uses the
embedding backend. Real BGE improves dense recall@10 by 0.0816 over hash and
raises hybrid recall@1 from 0.4010 to 0.5799, but it still does not beat BM25 on
recall@5/MRR for this small, keyword-heavy corpus.

---

## Honest analysis

**Which leg wins.** With real BGE, BM25 wins dense on MRR (0.6980 vs 0.6834)
and recall@10 (0.9653 vs 0.9583), but loses narrowly on recall@5 (0.8941 vs
0.8993) and clearly on recall@1 (0.4861 vs 0.4497). With hash, BM25 dominates
dense at every depth. Fusion beats *each* leg on average MRR, recall@1,
recall@3, recall@10 and nDCG@10 in both backends; recall@5 is the one depth where
hybrid does not dominate (0.9010 vs dense 0.8993 with BGE; 0.8628 vs sparse
0.8941 with hash).

**Where hybrid helps.** RRF converts moderate ranks in *both* legs into a top
hit. With BGE it lifts four cases to a better MRR than either leg alone — q017
("ceiling on calls"), q024 ("formal appraisals"), q041 (media-upload abstention)
each reach rank 1, and q042 (weekend on-call overtime) reaches rank 2. Aggregate
MRR gains are largest for paraphrases (BGE hybrid 0.6947 vs dense 0.5258 /
sparse 0.6015) and hard cases (0.7591 vs 0.6641 / 0.6742), where no single leg
is consistently right.

**Where hybrid hurts.** Fusion is not an oracle. Per case, the better *single*
leg still has a higher MRR in 12/44 BGE cases and 17/44 hash cases; hybrid only
beats that per-case best in 4 and 1 cases respectively. It wins on the mean
because it avoids the worst outliers, not because it is usually first. RRF also
dilutes a strong single-leg hit: a chunk ranked 1 by BM25 can be pushed below
chunks that rank moderately in both lists. Concrete regressions with BGE:
q018 (sparse rank 1 → hybrid rank 7), q030 (recall@5 drops by 0.667) and q032
(retention chunk falls from sparse rank 4 to hybrid rank 6). With hash, q043
falls from sparse rank 1 to hybrid rank 9, and q024 from rank 3 to rank 7.

**Per-difficulty observations.** Easy direct lookups are essentially saturated
at recall@5 (0.9583 BGE, 1.0000 hash hybrid); the remaining errors are
paraphrases and "list all" cases. Hard cases are uneven: with BGE, BM25 has the
best hard recall@5 (0.9280) while hybrid has the best hard MRR (0.7591); with
hash the hard recall@5 gap between BM25 and hybrid is 0.0909. The `contact`
tag is the weakest BGE slice (recall@5 0.5000, 2 cases — q048 dominates), and
`product` is 0.6562; the `precision`, `billing`, `storage` and `abstain` tags
are all at 1.0000 for BGE hybrid.

**Worst-missed cases (recall@5 == 0).** BGE hybrid misses q018 ("How long does
Nexora keep information before it is removed?", relevant
`doc_sample_bf5135cb74ac8f7f::c0000`; dense rank 9, sparse rank 1, hybrid rank
7), q032 ("Exactly how many days is the Nexora retention window?", same chunk;
dense 9, sparse 4, hybrid 6) and q048 ("List every Northwind Labs team email
address given in the product specification.", relevant
`doc_sample_d790c6bcffc2c816::c0006`; dense rank 9, sparse absent from the
10-candidate window, hybrid absent). Dense alone additionally misses q043. With hash, hybrid misses q015,
q024, q041, q043 (all sparse finds inside 10 but fusion pushes them past rank 5)
and q048 (no leg finds the chunk). The common pattern is not a missing document:
the evidence chunk exists, but either its vocabulary does not overlap the
paraphrased query (dense/hash) or the list-style answer is split across a chunk
that never enters the candidate window. These are retrieval-window and ranking
failures, not ingestion failures.

**Latency.** BM25 is essentially free (15 ms / 9 ms over 48 queries); dense
query encoding dominates (1022 ms / 119 ms). RRF fusion itself costs about
1 ms in total. The BGE run's 17.7 s wall time is mostly one-time model loading
and index rebuild, not per-query cost.

---

## End-to-end (mock provider)

Command: `scripts/run_eval.py --provider mock --limit 48`, run id
`eval_20261124T145837002933Z_cb14393d`, 48/48 cases, 0 errors, wall time
5.486 s (in-run duration 2426.75 ms). The trace now persists the final ranking,
so the retrieval metrics are real:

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

Counts: 31 answered, 17 abstained, 0 errors; latency p50/p95 come from the
report JSON. 2/48 cases passed the combined verdict.

**What this does and does not prove.** The mock provider is a deterministic
plumbing stub: it emits extractive answers from retrieved text and makes no
model judgements. These numbers validate the evaluation harness — trace
persistence, metric extraction, aggregation, citation checks and the SQLite/JSON
report trail — **not answer quality**. Do not quote the answer-similarity or
verdict numbers as a model baseline. A real-provider answer-quality measurement
now exists in the final section of [`docs/RESULTS_LLM.md`](RESULTS_LLM.md);
the ablation above is model-independent and does not require any key.

---

## Provider availability (2026-11-26)

Configured is not the same as usable. Gemini works with the default
`gemini-3.1-flash-lite`; `gemini-3.5-flash-lite` is faster but exhausted the
free-tier quota in an earlier run. OpenRouter has a key configured, but all
three free slugs returned 404. NVIDIA has a key configured, but three models
returned 410 (end of life, including the default since 2026-08-26). OpenCode
has no key. The measured real-provider rows below come from Gemini only; full
probe detail and the merged results are in [`docs/RESULTS_LLM.md`](RESULTS_LLM.md).

---

## Real-provider baseline (gemini/gemini-3.1-flash-lite)

Measured on 2026-11-25 with a real Gemini key supplied to the measurement
process as an environment variable for the session; no key was written to the
repository, logs or reports. Full method,
per-case taxonomy, worst cases and improvement ranking are in
[`docs/RESULTS_LLM.md`](RESULTS_LLM.md).

48/48 cases, 0 errors, 30 answered / 18 abstained. Headline numbers:
answer_similarity **0.3826** (mock 0.1820), citation_precision **0.7472**
(n=30; mock 0.3226), abstention_accuracy **0.7083** (mock 0.6458),
faithfulness **0.6111** (mock 0.8021), recall@k/mrr/ndcg@k **0.9045 / 0.6431 /
0.7026** (identical to mock: retrieval is model-independent). Trace provider mix
for this run: 39 `gemini`, 9 pre-generation abstentions, **0 mock** — not
contaminated. A separate 48-case attempt with `gemini-3.5-flash-lite` hit an
HTTP 429 at case 21 and mixed 8 degraded mock answers plus 24 degraded
abstentions; that run is documented there as contaminated and is not a quality
baseline. Only Gemini was exercised: OpenCode's key was expired, NVIDIA's
models were retired, and no OpenRouter key was available.

---

## Re-measurement after trust/metric fixes (gemini/gemini-3.1-flash-lite)

After `121a0dc`, `8b48021` and `75ba009`, the 48-case run
(`real-gemini-postfix`) gave 39 answered / 9 abstained, answer_similarity
0.4968 (was 0.3826), faithfulness 0.7917 (was 0.6111), abstention_accuracy
0.8542 (was 0.7083), citation_precision 0.7393 (n=39), and pass rate 23/48
(was 18/48); retrieval and citation_recall were essentially unchanged. Three
new diagnostic metrics were added (semantic_similarity 0.6092,
answer_containment 0.7481, numeric_agreement 0.8000, n=35) and are now shown
in the CLI table. **Integrity regression:** `wrong_fact` 0→1 (q030) and
`under_abstention` 0→1 (q042), so that rerank A/B was stopped at the time;
a separate cross-encoder study was measured later in
[`docs/RESULTS_RERANK.md`](RESULTS_RERANK.md). Provider mix was 45 gemini /
3 mock after a 429 at case 46. Full taxonomy, per-flip citation audit and
verdict are in [`docs/RESULTS_LLM.md`](RESULTS_LLM.md).

---

## Final merged measurement (gemini/gemini-3.1-flash-lite)

A clean 48-case arm was impossible after 389 upstream HTTP 503s and 28 timeouts;
eligible real-provider rows from six sessions were merged with
`scripts/merge_eval.py`. Compatibility now uses an answer-source fingerprint
(git revision is informational); the git rev was never actually recorded on the
source reports, so the old merge's "revision check" was caller-supplied only.
Final coverage is **41/48** (`provider_mix={'gemini': 41}`,
`contaminated=false`), missing q025, q026, q033, q035, q046, q047, q048.
The only fair comparison restricts the original baseline to the same 39 shared
ids: faithfulness 0.6709 → **0.8333**, answer_similarity 0.4322 → **0.5710**,
abstention_accuracy 0.7692 → **0.9231**, citation_recall 0.6667 → 0.6538,
answer_contains_expected 0.6154 → **0.5385** (lexical artifact; containment
0.8249 and semantic 0.6798 show the facts are present). `wrong_fact=0` and
`under_abstention=0`; no answered→abstained regressions. The original 48-case
numbers are not comparable (different denominators, missing ids skew hard).
Full provenance, taxonomy, citation-gap root causes and q030 rerank evidence
are in [`docs/RESULTS_LLM.md`](RESULTS_LLM.md).
