"""System routes: cheap health, redacted diagnostics and aggregate statistics."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nexora import __version__
from nexora.api.deps import get_repo, get_state
from nexora.api.schemas import (
    DocumentStats,
    HealthResponse,
    IndexInfo,
    ProviderStatus,
    QueryStats,
    SystemInfoResponse,
    SystemStatsResponse,
)

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    summary="Liveness and readiness",
)
def health(request: Request) -> JSONResponse:
    """Cheap check: SQLite counters plus settings only; never loads a model."""
    state = get_state(request)
    settings = state.settings
    report = state.repo.health() if state.repo is not None else {"ok": False}
    ok = bool(report.get("ok"))
    if state.router is not None:
        available = list(state.router.registry.available())
    else:
        available = [name for name, can_use in settings.provider_availability().items() if can_use]
    embedder = getattr(state.embedder, "name", None) or settings.embedding_backend
    payload = HealthResponse(
        status="ok" if ok else "degraded",
        version=__version__,
        documents=int(report.get("documents") or 0),
        chunks=int(report.get("chunks") or 0),
        embedder=str(embedder),
        llm={"primary": settings.llm_primary, "available": available},
    )
    return JSONResponse(status_code=200 if ok else 503, content=payload.model_dump(mode="json"))


def _providers(request: Request) -> list[ProviderStatus]:
    state = get_state(request)
    settings = state.settings
    health_data = (
        state.router.health()
        if state.router is not None
        else {
            name: {
                "available": available,
                "healthy": available,
                "cooldown_remaining_s": 0.0,
                "failures": 0,
                "successes": 0,
            }
            for name, available in settings.provider_availability().items()
        }
    )
    return [
        ProviderStatus(
            name=str(name),
            available=bool(info.get("available")),
            healthy=bool(info.get("healthy")),
            cooldown_remaining_s=float(info.get("cooldown_remaining_s") or 0.0),
            failures=int(info.get("failures") or 0),
            successes=int(info.get("successes") or 0),
        )
        for name, info in health_data.items()
    ]


def _index_info(request: Request) -> IndexInfo:
    state = get_state(request)
    if state.indexer is not None:
        stats = state.indexer.stats()
        raw_chunks = stats.get("sqlite_chunks")
        return IndexInfo(
            chunks=raw_chunks if isinstance(raw_chunks, int) else 0,
            documents=int(get_repo(request).document_stats()["documents"]),
            embedder=str(stats.get("embedder") or state.settings.embedding_backend),
            fingerprint=str(stats.get("fingerprint") or ""),
        )
    documents = int(get_repo(request).document_stats()["documents"])
    return IndexInfo(
        chunks=get_repo(request).count_chunks(),
        documents=documents,
        embedder=state.settings.embedding_backend,
        fingerprint="",
    )


@router.get(
    "/api/v1/system/info", response_model=SystemInfoResponse, summary="Redacted system info"
)
def system_info(request: Request) -> SystemInfoResponse:
    """Configuration and health diagnostics. ``Settings.redacted()`` only."""
    state = get_state(request)
    settings = state.settings
    stats = get_repo(request).document_stats()
    storage: dict[str, Any] = {
        "data_dir": str(settings.data_dir),
        "uploads_dir": str(settings.uploads_dir),
        "index_dir": str(settings.index_dir),
        "db_path": str(settings.db_path),
        "trace_dir": str(settings.trace_dir),
        "documents": int(stats["documents"]),
        "chunks": int(stats["total_chunks"]),
    }
    return SystemInfoResponse(
        app=settings.app_name,
        version=__version__,
        environment=settings.environment,
        settings=settings.redacted(),
        providers=_providers(request),
        index=_index_info(request),
        storage=storage,
    )


@router.get(
    "/api/v1/system/stats", response_model=SystemStatsResponse, summary="Aggregate statistics"
)
def system_stats(request: Request) -> SystemStatsResponse:
    state = get_state(request)
    repo = get_repo(request)
    documents = repo.document_stats()
    by_status = documents["by_status"]
    query_stats = repo.trace_stats()
    total = int(query_stats["count"])
    rate = float(query_stats["abstention_rate"])
    return SystemStatsResponse(
        documents=DocumentStats(
            total=int(documents["documents"]),
            ready=int(by_status.get("ready", 0)),
            failed=int(by_status.get("failed", 0)),
            processing=int(by_status.get("processing", 0)),
        ),
        chunks=repo.count_chunks(),
        queries=QueryStats(
            total=total,
            abstained=int(round(rate * total)),
            abstain_rate=round(rate, 6),
            p50_latency_ms=round(float(query_stats["latency_p50_ms"]), 4),
            p95_latency_ms=round(float(query_stats["latency_p95_ms"]), 4),
            avg_confidence=round(float(query_stats["avg_confidence"]), 6),
        ),
        providers=state.router.stats() if state.router is not None else {},
    )
