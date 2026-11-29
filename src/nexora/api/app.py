"""FastAPI application factory.

Contract: ``create_app() -> FastAPI`` with CORS from ``settings.cors_origins``,
uniform JSON error envelopes, the four v1 routers and cheap ``GET /health``.
Middleware is registered CORS → security headers → body limit → rate limit →
request context; because FastAPI prepends, request context is outermost and
therefore observes every response, including early rejections.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from nexora import __version__
from nexora.api.deps import AppState, build_state, close_state
from nexora.api.middleware import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from nexora.api.routes.documents import router as documents_router
from nexora.api.routes.query import router as query_router
from nexora.api.routes.system import router as system_router
from nexora.config import Settings, get_settings
from nexora.core.errors import NexoraError, error_to_response
from nexora.core.logging import configure_logging, get_logger, get_request_id

logger = get_logger(__name__)


def _envelope(
    status: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build the documented ``{"error": {code, message, details}}`` body."""
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details or {}}},
        headers=headers,
    )


# Location of the built SPA. Resolved from this file so it does not depend on
# the process' working directory: <repo>/web/dist. Tests may monkeypatch it.
_WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"

# Client-side routes owned by the SPA (see web/src/App.tsx). Only these get a
# history fallback to index.html; other unknown paths keep the API's normal 404.
_SPA_ROUTE_PREFIXES = ("ask", "documents", "evaluation", "traces")


class SPAStaticFiles(StaticFiles):
    """``StaticFiles(html=True)`` with SPA history fallback.

    Starlette's HTML mode only serves ``index.html`` for directory URLs; a
    client-side route such as ``/documents/abc`` would otherwise 404. This
    subclass serves the same ``index.html`` for the SPA's routes while leaving
    assets and unrelated unknown paths to return a genuine 404.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        if self._is_spa_route(path):
            try:
                response = await super().get_response(path, scope)
            except StarletteHTTPException as exc:
                if exc.status_code != 404:
                    raise
                return self._index_response(scope)
            if response.status_code == 404:
                return self._index_response(scope)
            return response
        return await super().get_response(path, scope)

    @staticmethod
    def _is_spa_route(path: str) -> bool:
        candidate = Path(path)
        if candidate.suffix:
            return False
        parts = candidate.parts  # handles both "/" and Windows "\\" separators
        return bool(parts) and parts[0] in _SPA_ROUTE_PREFIXES

    def _index_response(self, scope: Scope) -> Response:
        full_path, stat_result = self.lookup_path("index.html")
        if stat_result is None:
            raise StarletteHTTPException(status_code=404)
        return self.file_response(full_path, stat_result, scope)


def create_app(
    settings: Settings | None = None,
    *,
    state: AppState | None = None,
) -> FastAPI:
    """Build the ASGI app, optionally with a pre constructed :class:`AppState`."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level, settings.log_json)
        current = state if state is not None else build_state(settings)
        app.state.nexora = current
        logger.info(
            "Nexora API started",
            extra={
                "version": __version__,
                "environment": settings.environment,
                "settings": settings.redacted(),
            },
        )
        try:
            yield
        finally:
            close_state(current)

    app = FastAPI(
        title="Nexora API",
        version=__version__,
        description=(
            "Local-first agentic RAG service: upload documents, ask grounded "
            "questions with citations, inspect traces and system health."
        ),
        docs_url="/docs",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    if state is not None:
        app.state.nexora = state

    # --- middleware (last added is outermost) ------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=int(settings.max_upload_mb) * 1024 * 1024 + 1024 * 1024,
    )
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)

    # --- exception handlers -----------------------------------------------
    @app.exception_handler(NexoraError)
    async def nexora_error_handler(_request: Request, exc: NexoraError) -> JSONResponse:
        body = error_to_response(exc)["error"]
        return _envelope(
            int(exc.status_code),
            str(body["code"]),
            str(body["message"]),
            dict(body.get("details") or {}),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Never echo ``input``: request bodies may contain untrusted text.
        errors = [
            {
                "loc": [str(part) for part in item.get("loc", ())],
                "msg": str(item.get("msg", "")),
                "type": str(item.get("type", "")),
            }
            for item in exc.errors()
        ]
        return _envelope(422, "validation_error", "Request validation failed", {"errors": errors})

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        codes = {
            400: "bad_request",
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            413: "payload_too_large",
            415: "unsupported_file",
            422: "validation_error",
            429: "rate_limited",
            503: "service_unavailable",
        }
        return _envelope(
            int(exc.status_code),
            codes.get(int(exc.status_code), "http_error"),
            str(exc.detail),
            {},
            dict(exc.headers or {}),
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, _exc: Exception) -> JSONResponse:
        request_id = get_request_id() or "-"
        logger.exception(
            "Unhandled API error",
            extra={"path": request.url.path, "request_id": request_id},
        )
        return _envelope(
            500,
            "internal_error",
            "An unexpected error occurred.",
            {"request_id": request_id},
        )

    # --- routers -----------------------------------------------------------
    app.include_router(documents_router)
    app.include_router(query_router)
    app.include_router(system_router)
    try:
        from nexora.api.routes.evaluation import router as evaluation_router
    except Exception as exc:  # stage 8 may still be filling this module in
        logger.warning("evaluation router unavailable: %s", exc)
    else:
        app.include_router(evaluation_router)

    # --- static SPA (registered last so API/docs/health keep priority) -------
    web_dist = Path(_WEB_DIST)
    if web_dist.is_dir():
        app.mount("/", SPAStaticFiles(directory=str(web_dist), html=True), name="web")
        logger.info("Serving web SPA from %s", web_dist)

    return app


app = create_app()


def main() -> None:
    """Entrypoint for ``python -m nexora.api.app``."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "nexora.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    main()
