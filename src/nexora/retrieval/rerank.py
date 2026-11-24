"""Optional cross-encoder reranking (off by default).

The reranker is part of the retrieval interface but is never loaded unless
``NEXORA_ENABLE_RERANK=true``. Any failure — missing model, download error,
OOM, bad output — logs a warning and returns the RRF order unchanged.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from nexora.config import Settings
from nexora.models import RetrievedChunk

logger = logging.getLogger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Reorder hydrated candidates using query/document relevance."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        ...


class NoOpReranker:
    """Return candidates unchanged (the default, offline path)."""

    name = "none"

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if top_k is None:
            return list(chunks)
        return list(chunks[: max(0, top_k)])


class CrossEncoderReranker:
    """Lazy ``sentence_transformers.CrossEncoder`` reranker."""

    def __init__(self, model_name: str, enabled: bool = True) -> None:
        self.name = model_name
        self.enabled = enabled
        self._model = None  # type: ignore[assignment]

    def _load(self):  # noqa: ANN202 - third-party type deliberately not imported
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not self.enabled or not chunks:
            return list(chunks)
        try:
            model = self._load()
            pairs = [[query, chunk.text] for chunk in chunks]
            scores = model.predict(pairs)
            order = sorted(
                range(len(chunks)),
                key=lambda index: (-float(scores[index]), chunks[index].chunk_id),
            )
            reranked = [chunks[index] for index in order]
        except Exception as exc:
            logger.warning(
                "cross-encoder reranking failed; returning input order unchanged: %s",
                exc,
                extra={"model": self.name},
            )
            return list(chunks)
        return reranked[: max(0, top_k)] if top_k is not None else reranked


def get_reranker(settings: Settings) -> Reranker:
    """Build the configured reranker; return a no-op when disabled."""
    if not settings.enable_rerank:
        return NoOpReranker()
    return CrossEncoderReranker(settings.rerank_model, enabled=True)
