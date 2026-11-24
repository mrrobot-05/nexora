"""Chroma dense vector store wrapper.

Contract: upsert(chunks, vectors), query(vector, top_k) -> list[(chunk_id, dist)],
delete_doc(doc_id). Collection name from Settings; cosine distance; persist to
settings.index_dir. Every result carries chunk_id for provenance lookup.
"""
# TODO(stage-4): implement Chroma collection management and queries.
