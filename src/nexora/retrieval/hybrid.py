"""Hybrid dense + sparse retrieval fused with Reciprocal Rank Fusion (RRF).

This module owns the retrieval result type and the pure RRF helper. The
convenience stack factory that wires embedder, indexes, indexer and retriever
lives in :mod:`nexora.indexing.service` (one factory, no import cycle).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from nexora.config import Settings
from nexora.core.errors import NexoraError
from nexora.models import RetrievedChunk
from nexora.storage.repository import Repository

from ..indexing.bm25 import BM25Index
from ..indexing.embeddings import Embedder
from ..indexing.vector_store import ChromaVectorStore
from .rerank import Reranker, get_reranker

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result of one hybrid retrieval pass.

    ``dense_candidates``/``sparse_candidates`` are populated only when
    ``return_candidates=True``; ``chunks`` is always the final, hydrated list.
    """

    chunks: list[RetrievedChunk] = field(default_factory=list)
    dense_candidates: list[RetrievedChunk] = field(default_factory=list)
    sparse_candidates: list[RetrievedChunk] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(
    legs: list[list[str]],
    k: int,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: ``score(c) = sum(1 / (k + rank))``.

    Ranks are 1-based, a chunk missing from a leg contributes zero, duplicate
    ids within one leg count only once, and ties break deterministically by
    chunk id. Pure function: no store, no I/O, no model.
    """
    if k < 0:
        raise ValueError("rrf_k must be >= 0")
    scores: dict[str, float] = {}
    for leg in legs:
        # A repeated id in one leg must not advance the rank of later ids:
        # rank the distinct ids, in first-seen order, from 1..n.
        unique_leg = dict.fromkeys(leg)
        seen: set[str] = set()
        for rank, chunk_id in enumerate(unique_leg, start=1):
            if chunk_id in seen:
                continue  # second line of defence; dedup above is authoritative
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """Dense Chroma + sparse BM25 with RRF and SQLite provenance hydration."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25: BM25Index,
        repo: Repository,
        embedder: Embedder,
        settings: Settings,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25
        self.repo = repo
        self.embedder = embedder
        self.settings = settings
        self.reranker = reranker if reranker is not None else get_reranker(settings)

    def _filenames(self, doc_ids: set[str]) -> dict[str, str]:
        """Resolve document filenames in one repository query per call."""
        if not doc_ids:
            return {}
        result: dict[str, str] = {}
        # Repository exposes no bulk-by-ids method; list_documents is one query.
        for document in self.repo.list_documents(limit=max(1000, len(doc_ids))):
            if document.doc_id in doc_ids:
                result[document.doc_id] = document.filename
        for doc_id in doc_ids - result.keys():
            try:
                result[doc_id] = self.repo.get_document(doc_id).filename
            except Exception:
                logger.warning("cannot hydrate filename for document %s", doc_id)
        return result

    def _hydrate(
        self,
        chunk_ids: list[str],
        scores: dict[str, float],
        dense: dict[str, float] | None = None,
        sparse: dict[str, float] | None = None,
    ) -> list[RetrievedChunk]:
        """Join chunk + document metadata; drop anything unresolvable."""
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return []
        chunks = self.repo.get_chunks_by_ids(unique_ids)
        filenames = self._filenames({chunk.doc_id for chunk in chunks})
        by_id: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            filename = filenames.get(chunk.doc_id)
            if filename is None:
                continue  # fail closed: never fabricate provenance
            by_id[chunk.chunk_id] = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=float(scores.get(chunk.chunk_id, 0.0)),
                dense_score=(
                    float(dense[chunk.chunk_id])
                    if dense is not None and chunk.chunk_id in dense
                    else None
                ),
                sparse_score=(
                    float(sparse[chunk.chunk_id])
                    if sparse is not None and chunk.chunk_id in sparse
                    else None
                ),
                page=chunk.page,
                section=chunk.section,
                filename=filename,
            )
        return [by_id[chunk_id] for chunk_id in unique_ids if chunk_id in by_id]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        return_candidates: bool = False,
    ) -> RetrievalResult:
        """Retrieve, fuse, hydrate and (optionally) rerank evidence.

        An explicitly empty ``doc_ids`` returns nothing rather than silently
        searching the whole corpus. If one leg fails the other still runs;
        if both legs fail a ``NexoraError`` is raised.
        """
        started = time.perf_counter()
        result = RetrievalResult()
        if doc_ids is not None and not doc_ids:
            result.timings_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        dense_raw: list[tuple[str, float, str]] = []
        sparse_raw: list[tuple[str, float]] = []
        errors: dict[str, str] = {}

        leg_start = time.perf_counter()
        try:
            dense_raw = self.vector_store.query(
                query, top_k=self.settings.dense_top_k, doc_ids=doc_ids
            )
        except Exception as exc:
            errors["dense"] = str(exc)
            logger.warning("dense retrieval leg failed: %s", exc, extra={"leg": "dense"})
        result.timings_ms["dense"] = (time.perf_counter() - leg_start) * 1000

        leg_start = time.perf_counter()
        try:
            sparse_raw = self.bm25.search(query, top_k=self.settings.sparse_top_k, doc_ids=doc_ids)
        except Exception as exc:
            errors["sparse"] = str(exc)
            logger.warning("sparse retrieval leg failed: %s", exc, extra={"leg": "sparse"})
        result.timings_ms["sparse"] = (time.perf_counter() - leg_start) * 1000

        if len(errors) == 2:
            raise NexoraError(
                "both retrieval legs failed",
                code="retrieval_failed",
                details={"errors": errors},
            )

        fusion_start = time.perf_counter()
        fused = reciprocal_rank_fusion(
            [[chunk_id for chunk_id, _, _ in dense_raw], [chunk_id for chunk_id, _ in sparse_raw]],
            k=self.settings.rrf_k,
        )
        result.timings_ms["fusion"] = (time.perf_counter() - fusion_start) * 1000

        dense_scores = {chunk_id: score for chunk_id, score, _ in dense_raw}
        sparse_scores = {chunk_id: score for chunk_id, score in sparse_raw}
        fused_scores = dict(fused)
        hydration_start = time.perf_counter()
        hydrated = self._hydrate(
            [chunk_id for chunk_id, _ in fused],
            fused_scores,
            dense=dense_scores,
            sparse=sparse_scores,
        )
        result.timings_ms["hydration"] = (time.perf_counter() - hydration_start) * 1000

        if return_candidates:
            result.dense_candidates = self._hydrate(
                [chunk_id for chunk_id, _, _ in dense_raw], dense_scores
            )
            result.sparse_candidates = self._hydrate(
                [chunk_id for chunk_id, _ in sparse_raw], sparse_scores
            )

        if self.settings.enable_rerank and self.reranker is not None:
            rerank_start = time.perf_counter()
            try:
                hydrated = self.reranker.rerank(query, hydrated)
            except Exception as exc:  # rerankers must never break retrieval
                logger.warning("reranking failed; keeping RRF order: %s", exc)
            result.timings_ms["rerank"] = (time.perf_counter() - rerank_start) * 1000

        limit = self.settings.final_top_k if top_k is None else top_k
        result.chunks = hydrated[: max(0, limit)]
        result.timings_ms["total"] = (time.perf_counter() - started) * 1000
        return result


__all__ = ["HybridRetriever", "RetrievalResult", "reciprocal_rank_fusion"]
