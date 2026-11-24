"""Hybrid retriever: dense + sparse with Reciprocal Rank Fusion.

Contract: retrieve(query, top_k) -> list[RetrievedChunk]. Get dense_top_k from
Chroma and sparse_top_k from BM25, fuse with RRF (k=settings.rrf_k, default 60),
dedupe by chunk_id, hydrate provenance (doc_id/page/section/filename) from the
metadata store, then return final_top_k.
"""
# TODO(stage-4): implement RRF fusion and provenance hydration.
