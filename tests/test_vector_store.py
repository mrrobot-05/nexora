"""Chroma vector store tests against a temporary persistent directory."""

from __future__ import annotations

import pytest

from nexora.core.errors import NexoraError
from nexora.indexing.embeddings import HashEmbedder, reset_embedder_cache
from nexora.indexing.vector_store import ChromaVectorStore
from nexora.models import Chunk


def make_chunk(chunk_id: str, doc_id: str, text: str, index: int = 0, **kwargs) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        chunk_index=index,
        token_count=max(1, len(text.split())),
        **kwargs,
    )


@pytest.fixture
def store(tmp_settings):
    tmp_settings.embedding_backend = "hash"
    reset_embedder_cache()
    vector_store = ChromaVectorStore(tmp_settings, HashEmbedder(384))
    yield vector_store
    vector_store.close()
    reset_embedder_cache()


def test_upsert_query_count_and_similarity(store):
    assert store.count() == 0
    written = store.upsert(
        [
            make_chunk("d1c0", "d1", "refund policy: refunds within 30 days"),
            make_chunk("d2c0", "d2", "cooking recipe with flour and butter"),
        ]
    )
    assert written == 2
    assert store.count() == 2
    results = store.query("refund policy", top_k=2)
    assert results
    assert results[0][0] == "d1c0"
    assert results[0][1] > results[1][1]
    assert 0.0 <= results[0][1] <= 1.0
    assert results[0][2] == "refund policy: refunds within 30 days"
    assert store.health()["ok"] is True


def test_doc_ids_filter_and_delete_document(store):
    store.upsert(
        [
            make_chunk("d1c0", "d1", "refund policy refunds"),
            make_chunk("d2c0", "d2", "refund policy refunds"),
        ]
    )
    single = store.query("refund", top_k=5, doc_ids=["d2"])
    assert [chunk_id for chunk_id, _, _ in single] == ["d2c0"]

    multiple = store.query("refund", top_k=5, doc_ids=["d1", "d2"])
    assert {chunk_id for chunk_id, _, _ in multiple} == {"d1c0", "d2c0"}

    assert store.query("refund", top_k=5, doc_ids=[]) == []
    store.delete_document("d1")
    assert store.count() == 1
    assert [chunk_id for chunk_id, _, _ in store.query("refund", top_k=5)] == ["d2c0"]
    store.delete_document("missing")  # no-op
    assert store.count() == 1


def test_delete_chunks_and_reset(store):
    store.upsert(
        [
            make_chunk("d1c0", "d1", "alpha text"),
            make_chunk("d1c1", "d1", "beta text"),
        ]
    )
    store.delete_chunks(["d1c0"])
    assert store.count() == 1
    store.reset()
    assert store.count() == 0
    assert store.query("anything", top_k=3) == []


def test_empty_collection_query_is_safe(store):
    assert store.query("no documents yet", top_k=10) == []
    assert store.query("", top_k=10) == []


def test_upsert_scalar_metadata_sentinels(store):
    store.upsert(
        [
            make_chunk("d1c0", "d1", "flat document"),
            make_chunk("d1c1", "d1", "paged document", page=3, section="Intro"),
        ]
    )
    stored = store._collection.get(ids=["d1c0", "d1c1"], include=["metadatas"])
    metas = dict(zip(stored["ids"], stored["metadatas"], strict=False))
    assert all(
        isinstance(value, (str, int, float, bool))
        for meta in metas.values()
        for value in meta.values()
    )
    assert metas["d1c0"]["page"] == -1
    assert metas["d1c0"]["section"] == ""
    assert metas["d1c1"]["page"] == 3
    assert metas["d1c1"]["section"] == "Intro"


def test_fingerprint_mismatch_raises(tmp_settings):
    tmp_settings.embedding_backend = "hash"
    reset_embedder_cache()
    first = ChromaVectorStore(tmp_settings, HashEmbedder(384))
    first.upsert([make_chunk("d1c0", "d1", "some text")])
    fingerprint = first.fingerprint
    first.close()

    with pytest.raises(NexoraError, match="reindex") as exc_info:
        ChromaVectorStore(tmp_settings, HashEmbedder(256))
    assert exc_info.value.code == "index_fingerprint_mismatch"
    assert exc_info.value.details["current_fingerprint"] != fingerprint
    reset_embedder_cache()
