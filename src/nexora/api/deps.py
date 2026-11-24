"""FastAPI dependency providers and application state wiring.

:func:`build_state` constructs the whole object graph once at startup; every
route receives it through :func:`get_state` (and the small typed aliases below),
which reads ``request.app.state.nexora``.  A missing state is reported as a
clear 503 rather than an attribute error.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException, Request

from nexora.config import Settings, get_settings
from nexora.core.logging import get_logger
from nexora.core.security import RateLimiter, hash_ip
from nexora.graph.workflow import NexoraGraph, build_graph
from nexora.indexing.service import NexoraIndexer, build_index_stack
from nexora.llm.registry import LLMRouter, ProviderRegistry
from nexora.observability.tracing import TraceStore
from nexora.storage.db import Database, init_db
from nexora.storage.repository import Repository

logger = get_logger(__name__)


@dataclass
class AppState:
    """Everything a request needs, built once per application lifespan."""

    settings: Settings
    repo: Repository | None = None
    indexer: NexoraIndexer | None = None
    retriever: Any | None = None
    graph: NexoraGraph | None = None
    router: LLMRouter | None = None
    trace_store: TraceStore | None = None
    rate_limiter: RateLimiter | None = None
    embedder: Any | None = None
    eval_jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    eval_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started_at: float = field(default_factory=time.time)


def _api_rate_limiter(settings: Settings) -> RateLimiter:
    """Bounded per-IP limiter; deliberately generous under ``environment=test``."""
    if settings.environment == "test":
        return RateLimiter(capacity=1_000_000, refill_per_sec=1_000_000)
    capacity = max(1, int(settings.rate_limit_burst))
    refill = max(0.0, float(settings.rate_limit_per_minute) / 60.0)
    return RateLimiter(capacity=capacity, refill_per_sec=refill)


def build_state(settings: Settings | None = None) -> AppState:
    """Build the database, indexes, LLM router, tracer, limiter and graph once."""
    settings = settings or get_settings()
    started = time.perf_counter()

    db: Database = init_db(settings.db_path)
    repo = Repository(db)
    indexer, retriever = build_index_stack(settings, repo)
    consistency = indexer.ensure_consistent()

    registry = ProviderRegistry(settings)
    router = LLMRouter(registry)
    trace_store = TraceStore(settings)
    rate_limiter = _api_rate_limiter(settings)
    embedder = getattr(getattr(indexer, "vector_store", None), "embedder", None)

    graph = build_graph(settings, repo)
    # ``build_graph`` is the canonical graph factory and builds its own stack for
    # standalone use. Adopt the state-owned components so ingestion, retrieval,
    # tracing and the workflow all share exactly one index and one router.
    previous_retriever = getattr(graph.nodes, "retriever", None)
    graph.nodes.retriever = retriever
    graph.nodes.router = router
    graph.nodes.trace_store = trace_store
    graph.nodes.repo = repo
    graph.repo = repo
    graph.trace_store = trace_store
    old_store = getattr(previous_retriever, "vector_store", None)
    new_store = getattr(retriever, "vector_store", None)
    if old_store is not None and old_store is not new_store:
        with suppress(Exception):
            old_store.close()

    state = AppState(
        settings=settings,
        repo=repo,
        indexer=indexer,
        retriever=retriever,
        graph=graph,
        router=router,
        trace_store=trace_store,
        rate_limiter=rate_limiter,
        embedder=embedder,
    )
    logger.info(
        "Nexora startup complete",
        extra={
            "startup_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "index_consistency": consistency,
            "settings": settings.redacted(),
        },
    )
    return state


def close_state(state: AppState | None) -> None:
    """Release owned handles; tolerant of partial construction and repeats."""
    if state is None:
        return

    indexer = state.indexer
    with suppress(Exception):
        store = getattr(indexer, "vector_store", None)
        if store is not None and hasattr(store, "close"):
            store.close()

    graph = state.graph
    if graph is not None:
        with suppress(Exception):
            owned_db = getattr(graph, "_owned_db", None)
            if owned_db is not None:
                owned_db.close()
                graph._owned_db = None

    router = state.router
    with suppress(Exception):
        for provider in getattr(getattr(router, "registry", None), "_providers", {}).values():
            aclose = getattr(provider, "aclose", None)
            if aclose is None:
                continue
            coroutine = aclose()
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(coroutine)
            else:
                asyncio.create_task(coroutine)  # noqa: RUF006 - best-effort shutdown

    with suppress(Exception):
        if state.repo is not None and state.repo.db is not None:
            state.repo.db.close()


def get_state(request: Request) -> AppState:
    """Return the application state, or fail loudly with a 503."""
    state = getattr(request.app.state, "nexora", None)
    if state is None:
        raise HTTPException(status_code=503, detail="Application state is not initialised")
    return state


def get_settings_dep(request: Request) -> Settings:
    return get_state(request).settings


def get_repo(request: Request) -> Repository:
    state = get_state(request)
    if state.repo is None:
        raise HTTPException(status_code=503, detail="Repository is not available")
    return state.repo


def get_graph(request: Request) -> NexoraGraph:
    state = get_state(request)
    if state.graph is None:
        raise HTTPException(status_code=503, detail="Query graph is not available")
    return state.graph


def get_indexer(request: Request) -> NexoraIndexer:
    state = get_state(request)
    if state.indexer is None:
        raise HTTPException(status_code=503, detail="Indexer is not available")
    return state.indexer


def get_trace_store(request: Request) -> TraceStore:
    state = get_state(request)
    if state.trace_store is None:
        raise HTTPException(status_code=503, detail="Trace store is not available")
    return state.trace_store


def get_llm_router(request: Request) -> LLMRouter:
    state = get_state(request)
    if state.router is None:
        raise HTTPException(status_code=503, detail="LLM router is not available")
    return state.router


def rate_limit_key(request: Request, settings: Settings) -> str:
    """Keyed hash of the client IP; raw addresses are never logged or stored."""
    client = request.client.host if request.client is not None else "unknown"
    salt = f"{settings.app_name}:{settings.api_base_url}"
    return hash_ip(client, salt)


__all__ = [
    "AppState",
    "build_state",
    "close_state",
    "get_graph",
    "get_indexer",
    "get_llm_router",
    "get_repo",
    "get_settings_dep",
    "get_state",
    "get_trace_store",
    "rate_limit_key",
]
