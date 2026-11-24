"""Public Pydantic schemas for the Nexora API.

The frozen domain models are defined canonically in :mod:`nexora.models` (see
``docs/ARCHITECTURE.md`` §3).  They are re-exported here explicitly so that API
consumers can keep importing them from ``nexora.api.schemas``; any schema used
only by an endpoint (and not part of the frozen domain contract) belongs in
this module.  The API-only envelopes below are the exact shapes documented in
``docs/API.md`` and consumed by ``frontend/api_client.py``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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


class _APIModel(BaseModel):
    """API envelopes ignore unknown fields, matching the domain model config."""

    model_config = ConfigDict(extra="ignore")


class ErrorBody(_APIModel):
    """Stable error payload carried by every non-2xx response."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(_APIModel):
    """Uniform API error wrapper: ``{"error": {...}}``."""

    error: ErrorBody


class DocumentListResponse(_APIModel):
    items: list[DocumentMeta]
    total: int
    limit: int
    offset: int


class ChunkListResponse(_APIModel):
    items: list[Chunk]
    total: int


class DeleteResponse(_APIModel):
    deleted: bool
    doc_id: str


class HealthResponse(_APIModel):
    status: str
    version: str
    documents: int
    chunks: int
    embedder: str
    llm: dict[str, Any]


class ProviderStatus(_APIModel):
    name: str
    available: bool
    healthy: bool
    cooldown_remaining_s: float
    failures: int
    successes: int


class IndexInfo(_APIModel):
    chunks: int
    documents: int
    embedder: str
    fingerprint: str


class SystemInfoResponse(_APIModel):
    app: str
    version: str
    environment: str
    settings: dict[str, Any]
    providers: list[ProviderStatus]
    index: IndexInfo
    storage: dict[str, Any]


class DocumentStats(_APIModel):
    total: int
    ready: int
    failed: int
    processing: int


class QueryStats(_APIModel):
    total: int
    abstained: int
    abstain_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_confidence: float


class SystemStatsResponse(_APIModel):
    documents: DocumentStats
    chunks: int
    queries: QueryStats
    providers: dict[str, Any]


class TraceSummary(_APIModel):
    trace_id: str
    query: str
    abstained: bool
    confidence: float
    latency_ms: float
    provider: str | None = None
    model: str | None = None
    created_at: str = ""


class TraceListResponse(_APIModel):
    items: list[TraceSummary]


class TraceDetail(_APIModel):
    trace_id: str
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    graph: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class UploadResponse(_APIModel):
    document: DocumentMeta
    dedupe: bool
    chunks: int


__all__ = [
    "AnswerPayload",
    "Chunk",
    "ChunkListResponse",
    "Citation",
    "DeleteResponse",
    "DocumentListResponse",
    "DocumentMeta",
    "DocumentStats",
    "DocumentStatus",
    "ErrorBody",
    "ErrorEnvelope",
    "GraphState",
    "HealthResponse",
    "IndexInfo",
    "LoadedDocument",
    "PageContent",
    "ProviderStatus",
    "QueryRequest",
    "QueryResponse",
    "QueryStats",
    "RetrievedChunk",
    "SystemInfoResponse",
    "SystemStatsResponse",
    "TraceDetail",
    "TraceListResponse",
    "TraceSummary",
    "UploadResponse",
    "ValidationResult",
]
