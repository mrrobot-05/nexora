"""Embedding backend tests: determinism, lexical sanity, factory and cache."""

from __future__ import annotations

import logging
import math
import socket
import sys
import types

import pytest

from nexora.config import Settings
from nexora.core.errors import NexoraError
from nexora.indexing import embeddings as emb_mod
from nexora.indexing.embeddings import (
    BGE_QUERY_INSTRUCTION,
    HashEmbedder,
    SentenceTransformerEmbedder,
    embedding_fingerprint,
    get_embedder,
    reset_embedder_cache,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    )


@pytest.fixture(autouse=True)
def _clean_cache():
    reset_embedder_cache()
    yield
    reset_embedder_cache()


def test_hash_embedder_determinism_and_dimension():
    embedder = HashEmbedder(dim=384)
    vectors = embedder.embed_documents(["refund policy", "refund policy", "cooking"])
    assert len(vectors) == 3
    assert all(len(vector) == 384 for vector in vectors)
    assert vectors[0] == vectors[1]
    assert vectors[0] != vectors[2]
    assert embedder.embed_query("refund policy") == vectors[0]
    assert embedder.name == "hash"
    assert embedder.dimension == 384
    assert embedder.is_ready()
    for value in vectors[0]:
        assert -1.0 <= value <= 1.0
    assert math.isclose(math.sqrt(sum(v * v for v in vectors[0])), 1.0, abs_tol=1e-9)


def test_hash_embedder_empty_string():
    embedder = HashEmbedder(384)
    assert embedder.embed_documents([]) == []
    empty = embedder.embed_documents([""])[0]
    assert len(empty) == 384
    assert all(value == 0.0 for value in empty)
    assert all(value == 0.0 for value in embedder.embed_query(""))


def test_hash_embedder_lexical_sanity():
    """A shared-word query must rank the relevant passage far above an unrelated one."""
    embedder = HashEmbedder(384)
    query = embedder.embed_query("refund policy")
    relevant = embedder.embed_documents(
        ["Refund policy: refunds within 30 days."]
    )[0]
    unrelated = embedder.embed_documents(
        ["Cooking recipe: preheat the oven and mix flour with butter and sugar."]
    )[0]
    good = cosine(query, relevant)
    bad = cosine(query, unrelated)
    assert good > 0.5, good
    assert bad < 0.2, bad
    assert good > bad + 0.3


def test_embedding_fingerprint_tracks_backend_and_dimension():
    assert embedding_fingerprint(HashEmbedder(384)) != embedding_fingerprint(
        HashEmbedder(256)
    )
    assert embedding_fingerprint(HashEmbedder(384)) == embedding_fingerprint(
        HashEmbedder(384)
    )


def test_get_embedder_hash_and_cache_reset():
    settings = Settings(embedding_backend="hash", embedding_dim=384)
    first = get_embedder(settings)
    assert isinstance(first, HashEmbedder)
    assert get_embedder(settings) is first
    reset_embedder_cache()
    assert get_embedder(settings) is not first


def test_get_embedder_auto_falls_back_offline(monkeypatch, caplog):
    """Any ST failure in auto mode logs once and uses hash embeddings."""
    settings = Settings(embedding_backend="auto", embedding_dim=384)

    class Broken:
        def is_ready(self) -> bool:
            raise RuntimeError("offline: cannot download model")

    monkeypatch.setattr(emb_mod, "_build_sentence_transformer", lambda _: Broken())
    with caplog.at_level(logging.WARNING, logger="nexora.indexing.embeddings"):
        embedder = get_embedder(settings)
        assert isinstance(embedder, HashEmbedder)
        assert get_embedder(settings) is embedder
    warnings = [r for r in caplog.records if "falling back" in r.message]
    assert len(warnings) == 1


def test_sentence_transformer_uses_bge_query_instruction(monkeypatch):
    """Fake the heavy dependency to verify lazy load, batching and instruction."""
    seen: dict[str, object] = {}

    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, **kwargs):
            seen["texts"] = texts
            seen["kwargs"] = kwargs
            return [[1.0] + [0.0] * 383 for _ in texts]

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = lambda name, device: FakeModel()
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", 384, 8)
    assert embedder._model is None  # lazy
    embedder.embed_documents(["a document"])
    assert seen["texts"] == ["a document"]
    kwargs = seen["kwargs"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is False
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["batch_size"] == 8

    embedder.embed_query("find refunds")
    assert seen["texts"] == [BGE_QUERY_INSTRUCTION + "find refunds"]

    plain = SentenceTransformerEmbedder("all-MiniLM-L6-v2", 384, 8)
    plain.embed_query("find refunds")
    assert seen["texts"] == ["find refunds"]


def test_sentence_transformer_dimension_mismatch(monkeypatch):
    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 768

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = lambda name, device: FakeModel()
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", 384, 8)
    with pytest.raises(NexoraError, match="dimension"):
        embedder.embed_documents(["hello"])


@pytest.mark.slow
@pytest.mark.network
def test_real_sentence_transformer_model():
    """Optional: run with NEXORA_TEST_SLOW_MODELS=1 and network available."""
    import os

    if os.getenv("NEXORA_TEST_SLOW_MODELS") != "1":
        pytest.skip("set NEXORA_TEST_SLOW_MODELS=1 to download the real model")
    try:
        socket.create_connection(("huggingface.co", 443), timeout=2).close()
    except OSError:
        pytest.skip("offline")
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", 384, 8)
    assert embedder.is_ready()
    assert len(embedder.embed_query("refund policy")) == 384
