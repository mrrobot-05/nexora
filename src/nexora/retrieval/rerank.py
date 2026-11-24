"""Optional cross-encoder reranking of fused candidates.

Contract: rerank(query, chunks, top_k) -> list[RetrievedChunk] using
cross-encoder/ms-marco-MiniLM-L-6-v2 when settings.enable_rerank is True.
"""
# TODO(stage-5): implement cross-encoder reranking with a safe passthrough fallback.
