"""Unit tests for the optional cross-encoder reranker (fully mocked, no network)."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from nexora.models import RetrievedChunk
from nexora.retrieval import rerank as rerank_module
from nexora.retrieval.rerank import (
    DEFAULT_RERANK_TOP_N,
    CrossEncoderReranker,
    NoOpReranker,
    get_reranker,
)

QUERY = "how long is the retention window?"


def _chunk(chunk_id: str, text: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc",
        text=text or f"passage for {chunk_id}",
        score=0.0,
        filename="policy.md",
    )


class FakeModel:
    """Minimal CrossEncoder stand-in recording every predict call."""

    def __init__(self, scores: list[float] | None = None, *, raises: bool = False) -> None:
        self.scores = scores
        self.raises = raises
        self.calls: list[list[list[str]]] = []

    def predict(self, pairs: list[list[str]]) -> list[float]:
        self.calls.append(pairs)
        if self.raises:
            raise RuntimeError("model unavailable")
        return self.scores if self.scores is not None else [0.0] * len(pairs)


@pytest.fixture
def fake_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> list[FakeModel]:
    """Replace sentence_transformers.CrossEncoder without importing torch."""
    created: list[FakeModel] = []

    def factory(name: str, **kwargs: Any) -> FakeModel:
        assert name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        model = FakeModel()
        created.append(model)
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=factory))
    return created


def test_lazy_load_and_reuse(fake_cross_encoder: list[FakeModel]) -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert fake_cross_encoder == []  # construction alone loads nothing
    chunks = [_chunk("a"), _chunk("b")]
    reranker.rerank(QUERY, chunks)
    reranker.rerank(QUERY, chunks)
    assert len(fake_cross_encoder) == 1
    assert fake_cross_encoder[0].calls == [
        [[QUERY, "passage for a"], [QUERY, "passage for b"]],
        [[QUERY, "passage for a"], [QUERY, "passage for b"]],
    ]


def test_ordering_by_score_and_stable_tie_break(
    fake_cross_encoder: list[FakeModel],
) -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker._model = FakeModel([0.1, 0.9, 0.5, 0.9])
    chunks = [_chunk("a"), _chunk("b"), _chunk("c"), _chunk("d")]
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks)] == [
        "b",
        "d",
        "c",
        "a",
    ]


def test_fallback_to_input_order_when_model_raises(
    fake_cross_encoder: list[FakeModel], caplog: pytest.LogCaptureFixture
) -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    broken = FakeModel(raises=True)
    reranker._model = broken
    chunks = [_chunk("c"), _chunk("a"), _chunk("b")]
    with caplog.at_level(logging.WARNING, logger=rerank_module.__name__):
        assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks)] == ["c", "a", "b"]
    assert "returning input order unchanged" in caplog.text
    # top_k must still be honoured on the failure path.
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks, top_k=2)] == ["c", "a"]


def test_empty_and_single_candidate(fake_cross_encoder: list[FakeModel]) -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert reranker.rerank(QUERY, []) == []
    assert fake_cross_encoder == []  # no candidate => no model load
    only = _chunk("only")
    assert reranker.rerank(QUERY, [only]) == [only]
    assert len(fake_cross_encoder[0].calls[0]) == 1


def test_window_trimming_keeps_unscored_tail() -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=2)
    model = FakeModel([0.1, 0.9])
    reranker._model = model
    chunks = [_chunk("a"), _chunk("b"), _chunk("c"), _chunk("d"), _chunk("e")]
    result = reranker.rerank(QUERY, chunks)
    assert model.calls == [[[QUERY, "passage for a"], [QUERY, "passage for b"]]]
    assert [chunk.chunk_id for chunk in result] == ["b", "a", "c", "d", "e"]
    # A non-positive window scores the full list.
    reranker.top_n = 0
    model.scores = [0.1, 0.9, 0.8, 0.7, 0.6]
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks)][:2] == ["b", "c"]
    assert len(model.calls[-1]) == 5


def test_disabled_reranker_never_loads_and_keeps_order(
    fake_cross_encoder: list[FakeModel],
) -> None:
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", enabled=False)
    chunks = [_chunk("b"), _chunk("a")]
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks, top_k=1)] == ["b"]
    assert fake_cross_encoder == []


def test_noop_reranker_preserves_order() -> None:
    reranker = NoOpReranker()
    chunks = [_chunk("c"), _chunk("a"), _chunk("b")]
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks)] == ["c", "a", "b"]
    assert chunks[0].chunk_id == "c"  # input list is never mutated
    assert [chunk.chunk_id for chunk in reranker.rerank(QUERY, chunks, top_k=2)] == ["c", "a"]
    assert reranker.name == "none"


def test_get_reranker_respects_flag_window_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        enable_rerank=False, rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    assert isinstance(get_reranker(settings), NoOpReranker)

    settings.enable_rerank = True
    monkeypatch.delenv("NEXORA_RERANK_TOP_N", raising=False)
    reranker = get_reranker(settings)
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.top_n == DEFAULT_RERANK_TOP_N == 20

    monkeypatch.setenv("NEXORA_RERANK_TOP_N", "0")
    assert get_reranker(settings).top_n == 0  # full-list sentinel
    monkeypatch.setenv("NEXORA_RERANK_TOP_N", "10")
    assert get_reranker(settings).top_n == 10
    monkeypatch.setenv("NEXORA_RERANK_TOP_N", "not-an-int")
    assert get_reranker(settings).top_n is None  # invalid value falls back to full
