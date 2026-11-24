"""BM25 sparse index using rank_bm25.BM25Okapi.

Contract: build(chunks), query(text, top_k) -> list[(chunk_id, score)],
persist/load index to disk. Tokens are lowercased word pieces.
"""
# TODO(stage-4): implement BM25 index construction, persistence and queries.
