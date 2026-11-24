"""Optional cross-encoder reranking (off by default).

The reranker is part of the retrieval interface but is never loaded unless
``NEXORA_ENABLE_RERANK=true``. Any failure — missing model, download error,
OOM, bad output — logs a warning and returns the RRF order unchanged.

Measured quality and CPU latency are documented in ``docs/RESULTS_RERANK.md``.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol, runtime_checkable

from nexora.config import Settings
from nexora.models import RetrievedChunk

logger = logging.getLogger(__name__)

#: Measured on the 48-case golden set: scoring the first 20 fused candidates
#: gives rankings identical to scoring all ~40, at roughly half the CPU cost
#: (see ``docs/RESULTS_RERANK.md``).  Zero/negative means "score the full list".
DEFAULT_RERANK_TOP_N = 20


@runtime_checkable
class Reranker(Protocol):
    """Reorder hydrated candidates using query/document relevance."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]: ...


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
    """Lazy ``sentence_transformers.CrossEncoder`` reranker.

    ``top_n`` limits scoring to the first N fused candidates (the rest keep
    their original RRF order behind the scored head).  ``None`` or a
    non-positive value scores every candidate.  The cross-encoder tokenises each
    ``(query, passage)`` pair to the model's ``max_seq_length`` (512 for
    ``ms-marco-MiniLM-L-6-v2``); the default batch size of 32 is used by
    ``CrossEncoder.predict``, so a typical 20-40 candidate window is one or two
    batches.
    """

    def __init__(
        self,
        model_name: str,
        enabled: bool = True,
        *,
        top_n: int | None = None,
    ) -> None:
        self.name = model_name
        self.enabled = enabled
        self.top_n = top_n
        self._model = None  # type: ignore[assignment]

    def _load(self):  # noqa: ANN202 - third-party type deliberately not imported
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.name)
        return self._model

    @staticmethod
    def _cut(chunks: list[RetrievedChunk], top_k: int | None) -> list[RetrievedChunk]:
        return list(chunks[: max(0, top_k)]) if top_k is not None else list(chunks)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not self.enabled or not chunks:
            return self._cut(chunks, top_k)
        try:
            window = (
                min(len(chunks), max(0, int(self.top_n)))
                if self.top_n is not None and int(self.top_n) > 0
                else len(chunks)
            )
            if window == 0:
                return self._cut(chunks, top_k)
            model = self._load()
            pairs = [[query, chunk.text] for chunk in chunks[:window]]
            scores = model.predict(pairs)
            order = sorted(
                range(window),
                key=lambda index: (-float(scores[index]), chunks[index].chunk_id),
            )
            reranked = [chunks[index] for index in order] + list(chunks[window:])
        except Exception as exc:
            logger.warning(
                "cross-encoder reranking failed; returning input order unchanged: %s",
                exc,
                extra={"model": self.name},
            )
            # A failed rerank must honour top_k just like a successful one.
            return self._cut(chunks, top_k)
        return self._cut(reranked, top_k)


def get_reranker(settings: Settings) -> Reranker:
    """Build the configured reranker; return a no-op when disabled."""
    if not settings.enable_rerank:
        return NoOpReranker()
    # ``rerank_top_n`` is deliberately not a Settings field: it is a tuning
    # knob for offline studies and can be supplied by env without changing the
    # public configuration surface.  Set NEXORA_RERANK_TOP_N=0 to score the
    # full fused candidate list instead of the measured default window.
    top_n = getattr(settings, "rerank_top_n", None)
    if top_n is None:
        raw = os.getenv("NEXORA_RERANK_TOP_N")
        if raw:
            try:
                top_n = int(raw)
            except ValueError:
                logger.warning("ignoring invalid NEXORA_RERANK_TOP_N=%r", raw)
        else:
            top_n = DEFAULT_RERANK_TOP_N
    return CrossEncoderReranker(settings.rerank_model, enabled=True, top_n=top_n)
