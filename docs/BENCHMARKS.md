# Nexora benchmark summary

An executive index of the measured results. Every number below is copied verbatim from an existing results document; no value is recomputed or rounded here. Raw machine-readable reports live in `reports/` (git-ignored), and the full analyses own the interpretation.

**Scope and methodology.** The 48-case golden set (see `data/eval/`) is run through the real chunker, with retrieval depth fixed at `k = 6`, RRF constant `k = 60`, local `BAAI/bge-small-en-v1.5` embeddings (384-d) and a CPU-only host. Cases with an empty relevant set are excluded rather than scored zero (`n_scored = 48` for every retrieval configuration). The hash rows use deterministic signed feature hashing at the same 384 dimensions. No LLM is called in the retrieval and rerank studies. Source: [docs/RESULTS.md](RESULTS.md) and [docs/RESULTS_RERANK.md](RESULTS_RERANK.md).

## Table 1 — dense / sparse / hybrid (BGE)

Source: [docs/RESULTS.md](RESULTS.md) §Retrieval quality (real BGE embeddings); report `reports/ablation_20261124T145749337505Z.json`. Means over 48 cases.

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.4497 | 0.7951 | 0.8993 | 0.9583 | 0.6834 | 0.7497 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | **0.5799** | **0.8472** | **0.9010** | **0.9792** | **0.7658** | **0.8214** | 48 |

Fusion beats both legs on mean MRR, recall@1, recall@3, recall@10 and nDCG@10; recall@5 is the one depth where hybrid does not dominate (0.9010 vs dense 0.8993).

## Table 2 — hash fallback

Source: [docs/RESULTS.md](RESULTS.md) §Hash fallback; report `reports/ablation_20261124T145814771427Z.json`. Same corpus and 48 scored cases.

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense (Chroma) | 0.3038 | 0.5938 | 0.7257 | 0.8767 | 0.5218 | 0.5942 | 48 |
| sparse (BM25) | 0.4861 | 0.8090 | 0.8941 | 0.9653 | 0.6980 | 0.7658 | 48 |
| hybrid (RRF) | 0.4010 | 0.7986 | 0.8628 | 0.9392 | 0.6431 | 0.7132 | 48 |

BM25 is identical in Tables 1 and 2 because it never uses the embedding backend.

## Table 3 — hybrid vs hybrid+rerank

Source: [docs/RESULTS.md](RESULTS.md) §Reranking (real BGE embeddings) and [docs/RESULTS_RERANK.md](RESULTS_RERANK.md) §Ablation tables; reports `reports/rerank_study_baseline.json` and `reports/rerank_study_full.json` (`reports/rerank_study_full.json` is the rerank row).

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | n_scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid (RRF) | 0.5799 | 0.8472 | 0.9010 | 0.9792 | 0.7658 | 0.8214 | 48 |
| hybrid+rerank | **0.6128** | 0.8333 | **0.9340** | **0.9896** | **0.8012** | **0.8368** | 48 |
| delta vs hybrid | **+0.0329** | **−0.0139** | **+0.0330** | +0.0104 | **+0.0354** | +0.0154 | n/a |

**Latency, exactly as recorded.** The rerank stage cost 31,257.99 ms over 48 queries (**651.2 ms/query**) in-study; controlled real-text windows measured ~0.5–1.5 s/query. The cost/benefit verdict gives **651–930 ms/query** in the study runs. Controlled alternating window measurements with real corpus text (one persistent reranker, 16 timed calls each on the first golden query):

| Window | median | mean | min | max |
| --- | ---: | ---: | ---: | ---: |
| top 10 | 537.2 ms | 548.2 ms | 408.5 ms | 702.4 ms |
| top 20 | 1,206.9 ms | 1,245.5 ms | 885.3 ms | 2,529.3 ms |
| full (24 candidates) | 1,508.5 ms | 1,492.5 ms | 1,097.9 ms | 1,729.4 ms |

Top 20 produces identical per-case rankings to the full window in all 48 cases and is the internal default when reranking is enabled; `NEXORA_ENABLE_RERANK=false` remains the default.

**The two recall@5 regressions** ([docs/RESULTS_RERANK.md](RESULTS_RERANK.md) §Regressions):

| Case | recall@5 hybrid → rerank | First-gold rank hybrid → rerank | Difficulty |
| --- | ---: | ---: | --- |
| q026 | 0.7500 → 0.5000 | 2 → 1 | hard |
| q043 | 1.0000 → 0.0000 | 5 → 8 | hard |

q048 is not a recall@5 regression: its gold chunk moves from absent in the hybrid window to rank 10 with reranking, still outside the top 5.

## Table 4 — real-provider like-for-like (39 shared ids)

Source: [docs/RESULTS_LLM.md](RESULTS_LLM.md) §Final merged measurement (2026-11-26); merged report `reports/final_merged_41.json`, answer-source fingerprint `8ab2080999ce…`. The original 48-case figures are not comparable with the merged set, so the baseline is restricted to the same 39 shared ids and recomputed with the same `aggregate()` path.

| Metric | Baseline on 39 | n | Merged on 39 | n | Delta / verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| recall@k | 0.9231 | 39 | 0.9231 | 39 | 0.0000 unchanged |
| mrr | 0.6291 | 39 | 0.6291 | 39 | 0.0000 unchanged |
| ndcg@k | 0.6998 | 39 | 0.6998 | 39 | 0.0000 unchanged |
| citation_precision | 0.7340 | 26 | 0.7344 | 32 | +0.0004 unchanged |
| citation_recall | 0.6667 | 39 | 0.6538 | 39 | −0.0129 unchanged |
| faithfulness | 0.6709 | 39 | 0.8333 | 39 | **+0.1624 improved** |
| answer_similarity | 0.4322 | 39 | 0.5710 | 39 | **+0.1388 improved** |
| semantic_similarity | n/a | 0 | 0.6798 | 39 | new diagnostic |
| answer_containment | n/a | 0 | 0.8249 | 39 | new diagnostic |
| numeric_agreement | n/a | 0 | 0.8387 | 31 | new diagnostic |
| abstention_accuracy | 0.7692 | 39 | 0.9231 | 39 | **+0.1539 improved** |
| answer_contains_expected | 0.6154 | 39 | 0.5385 | 39 | −0.0769 regressed (lexical) |

**Coverage and why it is partial.** A single clean 48-case arm could not be produced: two full attempts at `5a2f614` failed the contamination gate after **389 HTTP 503 "high demand" responses and 28 × 60 s timeouts**, plus one HTTP 429 quota exhaustion late in the second attempt. Eligible real-Gemini rows were assembled with `scripts/merge_eval.py` instead. Final coverage is **41/48** (`n_cases=41`, `provider_mix={'gemini': 41}`, `contaminated=false`); missing ids: q025, q026, q033, q035, q046, q047, q048. On the 41-row merged set `wrong_fact = 0` and `under_abstention = 0`. On 39 ids, 26 answered / 13 abstained became 32 / 7, with pass count 18 → 26 and no answered→abstained transition.

Contributing sessions (run ids from the provenance table in [docs/RESULTS_LLM.md](RESULTS_LLM.md)): `final2-gemini` `eval_20261125T193301682245Z_834b3b2b`; `final2-gemini-retry1` `eval_20261125T203204987502Z_eae8ca49`; `final2-rest-1` `eval_20261125T205950322795Z_fbd2d5f3`; `final2-rest-2` `eval_20261125T211239670979Z_ca485ba5`; `final3-rest-priority` `eval_20261125T213349321664Z_1947a9fb`; `final3-rest-second` `eval_20261125T214641699007Z_81cb5c36`.

## How to reproduce

The three commands below are the exact commands in [docs/RESULTS.md](RESULTS.md) (with its `PYTHONPATH` setup line); they reproduce Tables 1, 2 and the mock end-to-end harness:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers
.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend hash
.\.venv\Scripts\python.exe scripts/run_eval.py --provider mock --limit 48
```

Table 3 additionally uses `.\.venv\Scripts\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers --rerank` from the same results document. Table 4 requires real free-tier credentials and the merge step described in [docs/RESULTS_LLM.md](RESULTS_LLM.md); it is a merged, partial measurement, not a single reproducible 48-case run.

## Limitations of these numbers

- **Partial like-for-like sample.** Table 4 compares 39 shared ids, not 48; denominators differ and the missing ids skew hard/medium. Coverage is 41/48 — this is not a clean 48-case real evaluation.
- **Retrieval is model-independent.** The mock and real-provider runs report identical recall@k / MRR / nDCG@k (0.9045 / 0.6431 / 0.7026), and the ablation/rerank studies call no LLM at all. Retrieval numbers are not a measure of answer quality.
- **`answer_contains_expected` is a lexical artifact.** It fell 0.6154 → 0.5385 on the 39 ids while semantic similarity 0.6798, answer containment 0.8249 and numeric agreement 0.8387 indicate the facts are still present; the verdict gate remains lexical.
- **Seven golden-filename metric cases.** q021, q027, q032, q034, q036, q037 and q038 have `citation_parse_ok=true`, `quote_match_ratio=1.0` and exact support but fail `citation_recall < 1`: golden `must_cite_filenames` names a different document than the one cited for the same fact. This is a metric limitation, not a finding of wrong facts.
- **q030 remains a retrieval-depth miss.** The AES-256 gold chunk is dense #8, sparse #13, fused #8 and reranked #10 over the top-20 window — never in top-6 either way.
- **Free-tier variability.** Model availability and quotas change without notice; the configured NVIDIA model is EOL (HTTP 410), `gemini-3.5-flash-lite` hit HTTP 429 mid-run, and only Gemini was exercised in the real-provider measurement. These numbers do not generalise to other providers or models.
- **Mock numbers validate plumbing, not answers.** The mock eval confirms trace persistence, metric extraction, aggregation, citation checks and the SQLite/JSON report trail only; do not quote answer_similarity or verdict numbers from it as a model baseline.

Full methodology, per-case taxonomies, reliability caveats and report lineage: [docs/RESULTS.md](RESULTS.md), [docs/RESULTS_RERANK.md](RESULTS_RERANK.md), [docs/RESULTS_LLM.md](RESULTS_LLM.md) and [docs/EVALUATION.md](EVALUATION.md).
