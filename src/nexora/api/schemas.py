"""Public Pydantic schemas for the Nexora API.

The frozen domain models are defined canonically in :mod:`nexora.models` (see
``docs/ARCHITECTURE.md`` §3).  They are re-exported here explicitly so that API
consumers can keep importing them from ``nexora.api.schemas``; any schema used
only by an endpoint (and not part of the frozen domain contract) belongs in
this module.
"""

from __future__ import annotations

from nexora.models import (
    AnswerPayload,
    Chunk,
    Citation,
    DocumentMeta,
    DocumentStatus,
    GraphState,
    LoadedDocument,
    PageContent,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    ValidationResult,
)

__all__ = [
    "AnswerPayload",
    "Chunk",
    "Citation",
    "DocumentMeta",
    "DocumentStatus",
    "GraphState",
    "LoadedDocument",
    "PageContent",
    "QueryRequest",
    "QueryResponse",
    "RetrievedChunk",
    "ValidationResult",
]
