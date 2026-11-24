"""Orchestration: validate -> load -> chunk -> tag -> persist -> index.

Contract: ingest(path, tags) -> DocumentMeta. Compute sha256 for dedupe,
create DocumentMeta in SQLite, emit Chunks to the indexing stage, and update
status through pending/processing/ready/failed.
"""
# TODO(stage-3): implement the end-to-end ingestion orchestration.
