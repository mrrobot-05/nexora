# Measured cross-encoder reranking (Nexora)

All numbers below were produced locally on 2026-11-25 with the project venv
(Python 3.12.14, PyTorch 2.15.0+cpu — **no GPU**, despite one being present),
the committed 48-case golden set, `BAAI/bge-small-en-v1.5` embeddings and the
real `cross-encoder/ms-marco-MiniLM-L-6-v2` weights. No LLM was called: the
ablation path is model-independent. Raw JSON reports live in `reports/`
(gitignored) as `rerank_study_*.json`.

Commands (PowerShell, from the repository root):

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers --rerank
```

## Model and load cost

| Item | Measured |
| --- | --- |
| Model | `cross-encoder/ms-marco-MiniLM-L-6-v2` (6-layer MiniLM, 512-token pairs) |
| On-disk cache | 91.8 MB decimal / 87.56 MiB (14 files; `model.safetensors` 90.87 MB) |
| First load **including download** | 29.84 s (network, uncached) |
| Cold `CrossEncoder()` from cache | 2.77–2.90 s |
| Warm `CrossEncoder()` in-process | 2.31–2.42 s |
| `import sentence_transformers` | 8.41–9.96 s |
| Lazy-load check | constructing `CrossEncoderReranker` loads nothing; first `rerank()` loads once and reuses the model |

The model file was downloaded once and is now cached. `CrossEncoder.predict`
uses its default batch size of 32; a typical fused set is 20–40 candidates,
one or two batches. Passages longer than the model limit are truncated to
512 tokens per pair by the tokenizer (the corpus mean is 72.43 tokens/chunk,
max observed 1,384 characters).

## CPU scoring latency (20 candidates, synthetic ~450-char passages)

Persistent reranker instance, repeated calls; the cold call includes the lazy
load. These are isolated measurements with no other work in the process —
the in-study timings below are higher because they use real, longer chunk text
and ran alongside a concurrent evaluation worker.

| Measurement | ms |
| --- | ---: |
| Cold `rerank()` (load + first predict, 20 candidates) | 2,498.73 |
| Warm `predict()` 20 pairs, median (10 calls) | 209.33 |
| Warm `predict()` 20 pairs, mean / min / max | 221.09 / 188.52 / 274.15 |
| 10 queries over one reused reranker, total | 2,422.34 |
| Amortised per query (10 queries × 20 candidates) | **242.23** |
| Per-query min / median / max | 181.00 / 206.95 / 378.58 |

With real corpus text (mean 72 tokens/chunk, max 1,384 chars) the same
20-candidate score is 0.9–1.2 s/query (see the controlled window table below),
so the synthetic number is an optimistic lower bound. **Plain statement: on
this CPU the cross-encoder is pathologically slow for interactive use — even a
10-candidate window exceeds the 500 ms/query threshold on real text.** The
quality gain measured below is real, but the latency cost is severe.

## Ablation tables (real BGE embeddings)

Both runs use the same seed corpus (5 documents, 30 chunks, 72.43 tokens/chunk)
and 48 scored cases (`n_scored = 48` for every configuration).

### Without `--rerank` (`reports/rerank_study_baseline.json`)

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.4497 | 0.7951 | 0.8993 | 0.9583 | 0.6834 | 0.7497 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | 0.5799 | 0.8472 | 0.9010 | 0.9792 | 0.7658 | 0.8214 | 48 |
| hybrid+rerank | — | — | — | — | — | — | 0 — *skipped: reranking disabled* |

In-study time 1,150.75 ms total; dense leg 1,124.20 ms, sparse leg 16.30 ms,
RRF fusion 1.42 ms. Wall time 19.16 s (includes BGE load and index rebuild).

### With `--rerank` (`reports/rerank_study_full.json`)

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.4497 | 0.7951 | 0.8993 | 0.9583 | 0.6834 | 0.7497 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | 0.5799 | 0.8472 | 0.9010 | 0.9792 | 0.7658 | 0.8214 | 48 |
| **hybrid+rerank** | **0.6128** | 0.8333 | **0.9340** | **0.9896** | **0.8012** | **0.8368** | 48 |

In-study time 32,501.70 ms total; dense leg 1,213.21 ms, sparse leg 16.92 ms,
fusion 1.56 ms, **rerank 31,257.99 ms (651.2 ms/query)**. Wall time 48.67 s.
The row is a real measurement, not a skip: the CLI sets
`NEXORA_ENABLE_RERANK=true` before building settings.

Deltas vs hybrid: recall@1 **+0.0329**, recall@3 **−0.0139**, recall@5
**+0.0330**, recall@10 +0.0104, MRR **+0.0354**, nDCG@10 +0.0154.
Failures (recall@5 == 0) drop from 3 (q018, q032, q048) to 2 (q043, q048).

## Per-difficulty: hybrid → hybrid+rerank

| Level | n | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| easy | 12 | 0.7500 → **0.8333** | 0.9583 → 0.9583 | 0.9583 → **1.0000** | 1.0000 → 1.0000 | 0.8611 → **0.9028** | 0.8989 → **0.9270** |
| medium | 14 | 0.5714 → 0.5714 | 0.7857 → 0.7857 | 0.8571 → **0.9286** | 0.9286 → **1.0000** | 0.6947 → **0.7179** | 0.7518 → **0.7857** |
| hard | 22 | 0.4924 → **0.5189** | 0.8258 → 0.7955 | 0.8977 → 0.9015 | 1.0000 → 0.9773 | 0.7591 → **0.7989** | 0.8234 → 0.8201 |

The hypothesis "reranking helps most where lexical overlap is weak" is only
partly supported: MRR improves on all three slices (+0.0417 easy, +0.0232
medium, +0.0398 hard), and recall@5 improves most on **medium** (+0.0715),
not hard (+0.0038). Hard cases pay a recall@3 (−0.0303) and recall@10 (−0.0227)
loss; the hard MRR win comes from promoting the *first* relevant chunk even
when other gold chunks are pushed out of the window.

## The three known misses from `docs/RESULTS.md`

| Case | Query | Gold chunk | Hybrid rank | Reranked rank | Fixed at @5? |
| --- | --- | --- | ---: | ---: | --- |
| q018 | "How long does Nexora keep information before it is removed?" | `doc_sample_bf5135cb74ac8f7f::c0000` | 7 | **4** | **yes** |
| q032 | "Exactly how many days is the Nexora retention window?" | `doc_sample_bf5135cb74ac8f7f::c0000` | 6 | **5** | **yes** |
| q048 | "List every Northwind Labs team email address given in the product specification." | `doc_sample_d790c6bcffc2c816::c0006` | absent | 10 | no (still outside @5, but now inside @10) |

Two of the three known misses are fixed at recall@5; the third is moved into
the top 10 but not the top 5. q048's evidence chunk is in the candidate list
but is not the best semantic match for a list-style query.

## Regressions

Top-5 quality regressions (recall@5 strictly lower after reranking):

| Case | recall@5 hybrid → rerank | First-gold rank hybrid → rerank | Difficulty |
| --- | ---: | ---: | --- |
| q026 | 0.7500 → 0.5000 | 2 → 1 | hard |
| q043 | 1.0000 → 0.0000 | 5 → 8 | hard |

q026 is a multi-gold case: its *first* relevant chunk moves up (2 → 1) but a
second gold chunk falls out of the top 5, so the recall@5 cell drops. q043 is
the one clean new top-5 miss.

Per-case first-gold rank moves (all 48 cases): 14 up, 8 down, 26 unchanged.
The eight rank-down cases are q001 (1→3), q016 (1→5), q017 (1→2), q025 (1→2),
q034 (1→2), q036 (1→2), q040 (2→4) and q043 (5→8). Improvements at recall@5:
q006 (0.5→1.0), q018 (0→1), q030 (0.333→0.667), q032 (0→1).

## Window tuning

The reranker only sees fused candidates, so scoring all of them is
unnecessary if the gain comes from the head of the list. Three full 48-case
runs (quality is deterministic; cross-encoder weights are cached):

| Window | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | In-study rerank ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full list (~24–40 candidates) | 0.6128 | 0.8333 | 0.9340 | 0.9896 | 0.8012 | 0.8368 | 651.2 |
| top 10 | 0.6128 | 0.8333 | 0.9340 | 0.9792 | 0.7991 | 0.8357 | 635.4 |
| top 20 | 0.6128 | 0.8333 | 0.9340 | 0.9896 | 0.8012 | 0.8368 | 932.3* |

\* The in-study timings were taken in sequential runs while another worker
was doing real LLM evaluations; they are not a controlled latency comparison
(for example top-20 appears slower than full only because it ran later).
Controlled, alternating measurements with **real corpus text** are the basis
of the decision; see the updated table below.

Top 20 produces **identical per-case rankings to the full window in all 48
cases** (0 differences), so it preserves every gain and every regression.
Top 10 changes 45 rankings, loses q048's top-10 recovery (recall@10 −0.0104)
and 0.0021 MRR — not worth the small extra saving. The implemented default
window is therefore **20** for enabled reranking; `NEXORA_RERANK_TOP_N=0`
restores full-list scoring, and any positive integer overrides the window.

### Controlled window latency with real corpus text

One persistent reranker, alternating windows over 16 timed calls each on the
first golden query (24 fused candidates, passage lengths 110–1,384 chars); the
lazy load is warmed before timing:

| Window | median | mean | min | max |
| --- | ---: | ---: | ---: | ---: |
| top 10 | 537.2 ms | 548.2 ms | 408.5 ms | 702.4 ms |
| top 20 | 1,206.9 ms | 1,245.5 ms | 885.3 ms | 2,529.3 ms |
| full (24 candidates) | 1,508.5 ms | 1,492.5 ms | 1,097.9 ms | 1,729.4 ms |

Top-20 is ~20% cheaper than full here while producing identical rankings. Even
so, **none of these windows is fast enough for an interactive speed-first
default on CPU**.

## Cost / benefit verdict

Quality-first: **worth it, but only with the 20-candidate window**. On the
48-case golden set, hybrid+rerank buys +0.0354 MRR, +0.0329 recall@1 and
+0.0330 recall@5 for a rerank stage costing 651–930 ms/query in the study runs
and ~0.5–1.5 s/query on real text in controlled measurements. That is roughly
30–60× the dense leg (~23 ms/query) and thousands of times BM25 (~0.3
ms/query); recall@3 actually drops 0.0139. Quality-first users who can
tolerate about a second per query should enable it; latency-first users should
not, and the >500 ms/query CPU threshold is explicitly crossed.

## Recommendation

* Keep `NEXORA_ENABLE_RERANK=false` as the default — the added CPU latency is
  not justified for a speed-first deployment, and the corpus is small enough
  that hybrid retrieval is already strong.
* For quality-first use, set `NEXORA_ENABLE_RERANK=true` (optionally
  `NEXORA_RERANK_TOP_N=20`, which is now the internal default). This fixes
  q018 and q032 and lifts MRR from 0.7658 to 0.8012.
* The default was **not** flipped by this study: that decision belongs to the
  project owner.
