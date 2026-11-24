"""Recovery paths: rebuild from SQLite and deterministic full reindex."""

from __future__ import annotations

import pytest

from nexora.indexing.embeddings import reset_embedder_cache
from nexora.indexing.service import build_index_stack
from nexora.ingestion.pipeline import IngestionService


@pytest.fixture
def stack(tmp_settings, repo):
    tmp_settings.embedding_backend = "hash"
    reset_embedder_cache()
    indexer, retriever = build_index_stack(tmp_settings, repo)
    yield indexer, retriever
    retriever.vector_store.close()
    reset_embedder_cache()


@pytest.fixture
def seeded(tmp_path, stack, tmp_settings, repo):
    refund = tmp_path / "refund.md"
    refund.write_text(
        "# Refunds\n\nRefund policy: refunds within 30 days of purchase.\n",
        encoding="utf-8",
    )
    cooking = tmp_path / "cooking.txt"
    cooking.write_text(
        "Cooking recipe: bake flour and butter for 30 minutes in the oven.\n",
        encoding="utf-8",
    )
    indexer, _ = stack
    service = IngestionService(repo, indexer, tmp_settings)
    results = [service.ingest_path(path) for path in (refund, cooking)]
    assert all(result.chunks for result in results)
    return results


def test_ensure_consistent_rebuilds_deleted_indexes(stack, seeded, repo):
    indexer, retriever = stack
    expected = repo.count_chunks()
    assert expected > 0
    before = [(c.chunk_id, c.score) for c in retriever.retrieve("refund").chunks]

    retriever.bm25.path.unlink(missing_ok=True)
    retriever.bm25.build([])
    retriever.vector_store.reset()

    report = indexer.ensure_consistent()
    assert report["bm25_rebuilt"] is True
    assert report["chroma_rebuilt"] is True
    assert report["consistent"] is True
    assert report["sqlite_chunks"] == expected
    assert report["chroma_chunks_after"] == expected
    assert report["bm25_chunks_after"] == expected
    assert retriever.bm25.path.exists()
    after = [(c.chunk_id, c.score) for c in retriever.retrieve("refund").chunks]
    assert after == before


def test_ensure_consistent_noop_when_healthy(stack, seeded):
    indexer, _ = stack
    report = indexer.ensure_consistent()
    assert report["chroma_rebuilt"] is False
    assert report["bm25_rebuilt"] is False
    assert report["consistent"] is True


def test_reindex_all_is_deterministic(stack, seeded):
    indexer, retriever = stack

    def snapshot():
        return [
            (c.chunk_id, round(c.score, 12), c.filename, c.text)
            for c in retriever.retrieve("refund policy", top_k=10).chunks
        ]

    before = snapshot()
    report = indexer.reindex_all()
    assert report["chunks"] > 0
    assert report["chroma_chunks"] == report["chunks"]
    assert report["bm25_chunks"] == report["chunks"]
    after = snapshot()
    assert before == after

    stats = indexer.stats()
    assert stats["sqlite_chunks"] == stats["chroma_chunks"] == stats["bm25_chunks"]
    assert stats["embedder"] == "hash"
    assert stats["fingerprint"] == report["fingerprint"]


def test_stack_factory_recovers_from_fingerprint_drift(stack, seeded, tmp_settings, repo):
    """A collection built by another embedder is dropped and rebuilt at startup."""
    from nexora.indexing.embeddings import HashEmbedder
    from nexora.indexing.vector_store import ChromaVectorStore

    indexer, retriever = stack
    assert indexer.stats()["sqlite_chunks"] > 0
    # Build a foreign-fingerprint collection over the same persisted directory.
    foreign = ChromaVectorStore(
        tmp_settings, HashEmbedder(512), reset_on_fingerprint_mismatch=True
    )
    foreign.upsert(seeded[0].chunks)
    foreign.close()

    rebuilt_indexer, rebuilt_retriever = build_index_stack(tmp_settings, repo)
    try:
        assert rebuilt_indexer.stats()["fingerprint"] != foreign.fingerprint
        assert rebuilt_indexer.stats()["chroma_chunks"] == repo.count_chunks()
        assert rebuilt_retriever.retrieve("refund policy").chunks
    finally:
        rebuilt_retriever.vector_store.close()
