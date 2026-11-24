"""Pure RRF unit tests plus end-to-end retrieval with real ingestion."""

from __future__ import annotations

import math

import pytest

from nexora.core.errors import NexoraError
from nexora.indexing.embeddings import reset_embedder_cache
from nexora.indexing.service import build_index_stack
from nexora.ingestion.pipeline import IngestionService
from nexora.retrieval.hybrid import reciprocal_rank_fusion

# --- pure RRF ----------------------------------------------------------------


def test_rrf_rank_math():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], 60)
    scores = dict(fused)
    assert math.isclose(scores["a"], 1 / 61 + 1 / 62)
    assert math.isclose(scores["b"], 1 / 62)
    assert math.isclose(scores["c"], 1 / 63 + 1 / 61)
    assert [chunk_id for chunk_id, _ in fused] == ["a", "c", "b"]


def test_rrf_missing_from_leg_and_duplicate_ids():
    assert reciprocal_rank_fusion([["a"], []], 60) == [("a", 1 / 61)]
    assert reciprocal_rank_fusion([["a", "a"], []], 60) == [("a", 1 / 61)]
    assert reciprocal_rank_fusion([[], []], 60) == []


def test_rrf_deterministic_tie_break():
    fused = reciprocal_rank_fusion([["b"], ["a"]], 60)
    assert [chunk_id for chunk_id, _ in fused] == ["a", "b"]
    assert fused[0][1] == fused[1][1]


# --- integration --------------------------------------------------------------


@pytest.fixture
def stack(tmp_settings, repo):
    tmp_settings.embedding_backend = "hash"
    tmp_settings.final_top_k = 6
    reset_embedder_cache()
    indexer, retriever = build_index_stack(tmp_settings, repo)
    yield indexer, retriever
    retriever.vector_store.close()
    reset_embedder_cache()


@pytest.fixture
def ingested(tmp_path, stack, tmp_settings, repo):
    refund = tmp_path / "refund_policy.md"
    refund.write_text(
        "# Refund Policy\n\n"
        "Refund policy: refunds within 30 days. "
        "Refund requests go to support@example.com. "
        "The purchase refund window is thirty days.\n",
        encoding="utf-8",
    )
    cooking = tmp_path / "cooking.txt"
    cooking.write_text(
        "Cooking recipe: preheat the oven to 350 degrees. "
        "Mix flour, butter and sugar, then bake for 30 minutes.\n",
        encoding="utf-8",
    )
    fitz = pytest.importorskip("fitz", reason="PyMuPDF is required for the PDF fixture")
    gardening = tmp_path / "gardening.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Gardening guide: water the plants daily and add compost to the soil.",
        fontsize=12,
    )
    pdf.save(str(gardening))
    pdf.close()

    indexer, _ = stack
    service = IngestionService(repo, indexer, tmp_settings)
    results = [service.ingest_path(path) for path in (refund, cooking, gardening)]
    assert all(not result.dedupe for result in results)
    assert all(result.chunks for result in results)
    return {
        "refund": results[0].document,
        "cooking": results[1].document,
        "gardening": results[2].document,
    }


def test_keyword_and_paraphrase_queries_surface_right_doc(stack, ingested):
    _, retriever = stack
    for query in ("refund policy 30 days", "money back for a purchase"):
        result = retriever.retrieve(query, return_candidates=True)
        top3 = [chunk.filename for chunk in result.chunks[:3]]
        assert "refund_policy.md" in top3, (query, top3)
        assert result.chunks
        assert result.dense_candidates
        assert result.sparse_candidates
        for chunk in result.chunks:
            assert chunk.filename
            assert chunk.doc_id
            assert chunk.text
            assert math.isfinite(chunk.score)

    keyword = retriever.retrieve("refund policy")
    assert any(chunk.section == "Refund Policy" for chunk in keyword.chunks)
    garden = retriever.retrieve("gardening plants compost")
    assert any(chunk.page == 1 for chunk in garden.chunks)


def test_doc_ids_filter_and_top_k(stack, ingested):
    _, retriever = stack
    filtered = retriever.retrieve("refund", doc_ids=[ingested["cooking"].doc_id])
    assert filtered.chunks
    assert {chunk.doc_id for chunk in filtered.chunks} == {
        ingested["cooking"].doc_id
    }
    assert retriever.retrieve("refund", doc_ids=[]).chunks == []

    truncated = retriever.retrieve("refund", top_k=1)
    assert len(truncated.chunks) == 1
    assert "total" in truncated.timings_ms


def test_graceful_leg_failure_and_both_fail(stack, ingested, monkeypatch):
    _, retriever = stack
    monkeypatch.setattr(
        retriever.bm25,
        "search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("sparse down")),
    )
    dense_only = retriever.retrieve("refund policy")
    assert dense_only.chunks
    assert dense_only.chunks[0].dense_score is not None

    monkeypatch.setattr(
        retriever.vector_store,
        "query",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("dense down")),
    )
    with pytest.raises(NexoraError, match="both retrieval legs failed"):
        retriever.retrieve("refund policy")


def test_candidates_and_scores(stack, ingested):
    _, retriever = stack
    result = retriever.retrieve("refund policy", top_k=3, return_candidates=True)
    assert len(result.chunks) <= 3
    assert result.chunks[0].score >= result.chunks[-1].score
    assert result.chunks[0].filename == "refund_policy.md"
    assert any(chunk.dense_score is not None for chunk in result.chunks)
    assert any(chunk.sparse_score is not None for chunk in result.chunks)
