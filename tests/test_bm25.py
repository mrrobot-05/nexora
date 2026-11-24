"""BM25 tests: ranking, filters, persistence and failure signals."""

from __future__ import annotations

import pickle

import pytest

from nexora.indexing.bm25 import BM25Index, tokenize, tokenizer_fingerprint
from nexora.models import Chunk


def make_chunk(chunk_id: str, doc_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        chunk_index=0,
        token_count=max(1, len(text.split())),
    )


CHUNKS = [
    make_chunk(
        "d1c0",
        "d1",
        "Refund policy: refunds are allowed within 30 days of purchase.",
    ),
    make_chunk(
        "d2c0",
        "d2",
        "Cooking recipe: preheat the oven and bake with flour and butter.",
    ),
    make_chunk(
        "d3c0",
        "d3",
        "Gardening guide: water the plants and add compost to the soil.",
    ),
]


@pytest.fixture
def index(tmp_settings):
    return BM25Index(tmp_settings)


def test_tokenize_drops_stopwords_without_stemming():
    assert tokenize("The Refunds are REFUNDED!") == ["refunds", "refunded"]
    assert "running" in tokenize("Running runners run")


def test_ranking_sanity(index):
    index.build(CHUNKS)
    results = index.search("refund policy", top_k=3)
    assert results[0][0] == "d1c0"
    assert results[0][1] > results[1][1]
    assert index.count() == 3
    assert index.health()["ok"] is True


def test_doc_filter_and_empty_filter(index):
    index.build(
        [
            *CHUNKS,
            make_chunk("d1c1", "d1", "Another refund statement for the same document."),
        ]
    )
    filtered = index.search("refund", top_k=10, doc_ids=["d1"])
    assert filtered
    assert all(chunk_id.startswith("d1") for chunk_id, _ in filtered)
    assert index.search("refund", top_k=10, doc_ids=[]) == []


def test_deterministic_tie_break(index):
    index.build(
        [
            make_chunk("b", "d1", "identical text about refunds"),
            make_chunk("a", "d2", "identical text about refunds"),
        ]
    )
    results = index.search("refunds", top_k=2)
    assert [chunk_id for chunk_id, _ in results] == ["a", "b"]
    assert results[0][1] == results[1][1]


def test_incremental_add_and_remove_document(index):
    index.build([CHUNKS[1]])
    index.add([CHUNKS[0]])
    assert index.count() == 2
    assert index.search("refund policy", top_k=2)[0][0] == "d1c0"
    index.remove_document("d1")
    assert index.count() == 1
    assert index.search("refund policy", top_k=2) == []
    index.remove_document("missing")  # no-op
    assert index.count() == 1


def test_empty_index_and_out_of_vocabulary_query(index):
    assert index.search("anything", top_k=5) == []
    index.build(CHUNKS)
    assert index.search("xylophone quantum", top_k=5) == []
    assert index.search("refund", top_k=0) == []


def test_persistence_round_trip(index, tmp_settings):
    index.build(CHUNKS)
    assert index.path == tmp_settings.index_dir / "bm25.pkl"
    assert index.save() is True
    reloaded = BM25Index(tmp_settings)
    assert reloaded.load() is True
    assert reloaded.count() == 3
    assert reloaded.search("refund policy", top_k=3) == index.search(
        "refund policy", top_k=3
    )


def test_corrupt_pickle_signals_rebuild(index):
    index.build(CHUNKS)
    index.path.write_bytes(b"not a pickle")
    fresh = BM25Index(index.settings)
    assert fresh.load() is False
    assert fresh.count() == 0
    assert fresh.search("refund", top_k=3) == []
    assert fresh.save() is True
    assert BM25Index(index.settings).load() is True


def test_tokenizer_version_mismatch_signals_rebuild(index):
    index.build(CHUNKS)
    assert index.save() is True
    with index.path.open("rb") as handle:
        payload = pickle.load(handle)
    payload["tokenizer_version"] = "tokenizer-from-the-future"
    with index.path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=4)
    fresh = BM25Index(index.settings)
    assert fresh.load() is False
    assert len(tokenizer_fingerprint()) == 12
    assert tokenizer_fingerprint() != payload["tokenizer_version"]
