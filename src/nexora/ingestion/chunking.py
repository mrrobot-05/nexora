"""Token-aware overlapping text chunker.

Contract: chunk(pages, *, chunk_size, chunk_overlap, min_chunk_chars)
-> list[Chunk] (see api/schemas.py). Preserve page and section provenance on
every chunk; produce stable chunk_ids via core.ids.new_chunk_id(doc_id, index).
"""
# TODO(stage-3): implement overlap-aware chunking with provenance.
