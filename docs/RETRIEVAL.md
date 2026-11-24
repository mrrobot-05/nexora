# Retrieval design (Nexora)

This document describes the indexing and retrieval stack implemented in
`src/nexora/indexing/` and `src/nexora/retrieval/`. See `ARCHITECTURE.md` §5 for
the frozen contract.

## Two legs

| Leg | Store | Candidate count | Score |
| --- | --- | --- | --- |
| Dense | Chroma persistent collection, cosine space | `NEXORA_DENSE_TOP_K` (20) | `1 - cosine_distance`, higher is better |
| Sparse | `rank_bm25.BM25Okapi` over the same chunk corpus | `NEXORA_SPARSE_TOP_K` (20) | raw BM25 score (may be negative) |

The query is embedded with the **same embedder instance/cache entry used at
index time**. Dense results are filtered with Chroma `where={"doc_id": {"$eq": ...}}`
for a single document or `{"$in": [...]}` for several. The sparse leg filters
using a parallel `doc_ids` list. An explicitly empty `doc_ids` list returns
nothing — it never silently becomes "search everything".

If one leg raises, the other still answers and a warning is logged. If both
fail, `retrieve()` raises `NexoraError(code="retrieval_failed")`; no chunks are
ever fabricated.

## Fusion: RRF, not score normalisation

Chroma similarity lives in `[0, 1]` (cosine) while BM25 scores are unbounded and
often negative; their distributions also shift with corpus size and term
frequency. Min-max or z-score normalisation would make the final ranking depend
on whichever candidate happens to be extremes in a given query.

Reciprocal Rank Fusion uses only ranks, so it needs no calibration:

```
score(c) = sum over legs of 1 / (rrf_k + rank_in_leg(c))
```

Ranks are 1-based, a chunk absent from a leg contributes zero, duplicate ids in
one leg count once, and equal scores are broken by `chunk_id` for
determinism. `rrf_k` defaults to 60 (the published default). The pure helper
`reciprocal_rank_fusion(legs, k)` is unit-tested without any store.

## Hydration and provenance

Fused ids are deduplicated and hydrated from SQLite with a single
`get_chunks_by_ids` call plus one `list_documents` call for filenames (not one
query per chunk). A result whose chunk or document row is missing is dropped
(fail closed). Every `RetrievedChunk` therefore carries `chunk_id`, `doc_id`,
`text`, `page`, `section`, `filename`, the fused `score` and both raw leg
scores. `dense_candidates` / `sparse_candidates` are filled when the caller
passes `return_candidates=True` (used by the graph for diagnostics).

## Fingerprint guard

`embedding_fingerprint(embedder)` is a short BLAKE2b hash of
`(embedder.name, dimension)`. It is stored in the Chroma collection metadata
alongside `{"hnsw:space": "cosine"}`. Direct `ChromaVectorStore` construction
**refuses** a collection with a different fingerprint and raises
`NexoraError(code="index_fingerprint_mismatch")` telling the caller to reindex:
mixing 384-d BGE vectors with a 256-d hash model would otherwise silently
produce garbage nearest neighbours. The stack factory
`build_index_stack(settings, repo)` catches that error, drops the collection
and rebuilds it from SQLite at startup.

## Rebuild-from-SQLite property

SQLite is the source of truth; Chroma and BM25 are derived artifacts.

* `NexoraIndexer.index_document` / `remove_document` keep both indexes in sync
  for each ingestion mutation.
* `ensure_consistent()` compares SQLite vs Chroma vs BM25 chunk counts and
  also checks that the BM25 pickle exists. Any drift (deleted index, partial
  write, crash) triggers a full rebuild from stored chunk text. It is called by
  `build_index_stack()` at application startup and logs a structured warning
  whenever drift is detected.
* `reindex_all()` always drops both indexes and rebuilds from SQLite. With the
  deterministic hash embedder this produces identical retrieval results.

BM25 persistence stores the corpus text (not `BM25Okapi` internals) with an
explicit pickle protocol, an index version and a fingerprint of the tokenizer
rules. Corrupt, missing or incompatible files simply return `False` from
`load()` and trigger a rebuild.

## Tokenizer choice

`tokenize()` lowercases, extracts `[a-z0-9]+` pieces and drops a small English
stopword list. There is **no stemming**: it adds a dependency, makes results
depend on a stemmer library version, and exact lexical matches work well enough
at this scale. Character 3-grams in the hash embedder (a separate, lexical
representation) provide robustness against small spelling variations. The
tokenizer rules are fingerprinted into the BM25 pickle so a future change
invalidates old artifacts instead of silently mixing tokenisations.

## Embedding backends

* `sentence_transformers` — `BAAI/bge-small-en-v1.5`, 384-d, normalised
  vectors, lazy model load, CPU by default. The BGE query instruction
  `"Represent this sentence for searching relevant passages: "` is prepended
  **only to queries**, because BGE retrievers were trained asymmetrically.
* `hash` — deterministic signed feature hashing (word tokens + character
  3-grams, BLAKE2b, L2-normalised). No download, no dependency, identical text
  gives an identical vector. Use `NEXORA_EMBEDDING_BACKEND=hash` as the fully
  offline path.
* `auto` — try sentence-transformers, log one warning on *any* failure and fall
  back to `hash` for the process.

## Tuning

| Setting | Default | Effect |
| --- | --- | --- |
| `NEXORA_DENSE_TOP_K` | 20 | Candidates from Chroma. Higher helps recall but adds RRF tail noise. |
| `NEXORA_SPARSE_TOP_K` | 20 | Candidates from BM25. Raise for keyword-heavy corpora. |
| `NEXORA_FINAL_TOP_K` | 6 | Results after fusion/rerank. Larger contexts cost more LLM tokens. |
| `NEXORA_RRF_K` | 60 | Rank-flattening constant. Small k favours top-ranked legs sharply; large k makes fusion flatter. |

Reranking is off by default (`NEXORA_ENABLE_RERANK=false`). When enabled, a
`CrossEncoderReranker` lazily loads `cross-encoder/ms-marco-MiniLM-L-6-v2`,
scores `(query, text)` pairs, and reorders fused candidates. By default it
scores only the first 20 fused candidates (`NEXORA_RERANK_TOP_N`; `0` means the
full list) and keeps any unscored tail in RRF order behind the scored head.
Any failure logs a warning and leaves RRF order unchanged.

Reranking has now been measured with the real cross-encoder on CPU: on the
48-case golden set it raises hybrid MRR from 0.7658 to 0.8012 and recall@5 from
0.9010 to 0.9340, at ~0.5–1.5 s of extra CPU latency per query on real text
(above the interactive 500 ms/query threshold). See
`RESULTS_RERANK.md` for the full ablation, per-difficulty breakdown, latency
measurements and the recommendation to keep the default off. The ablation CLI
wires `--rerank` to `NEXORA_ENABLE_RERANK=true`; `run_eval.py --rerank` does the
same for end-to-end runs.

## Public entry point

```
from nexora.indexing.service import build_index_stack
indexer, retriever = build_index_stack(settings, repo)

result = retriever.retrieve(query, top_k=None, doc_ids=None,
                            return_candidates=False)
# result.chunks: list[RetrievedChunk]
# result.dense_candidates / sparse_candidates: list[RetrievedChunk]
# result.timings_ms: dict[str, float]
```

The factory lives in `indexing/service.py` (not `retrieval/hybrid.py`) to keep
the dependency direction `indexing → retrieval` and avoid an import cycle.
