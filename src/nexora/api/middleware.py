"""Pure-ASGI security, sizing, request-context and rate-limit middleware.

All four middlewares work on the raw ASGI protocol so they see responses
before FastAPI's exception handlers and never depend on ``BaseHTTPMiddleware``'s
task-group semantics.  Request bodies are never logged.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nexora.core.errors import PayloadTooLargeError, error_to_response
from nexora.core.ids import new_request_id
from nexora.core.logging import _request_id, get_logger, set_request_id
from nexora.core.security import hash_ip

logger = get_logger(__name__)

_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}\Z")
_RATE_LIMITED_PATHS = frozenset({"/api/v1/query", "/api/v1/documents"})
_CSP = "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; sandbox"
# HTML documents (the SPA and its client-side routes) need same-origin assets:
# React sets inline ``style`` attributes, hence style-src's 'unsafe-inline';
# scripts stay 'self' (no 'unsafe-inline' and no 'unsafe-eval'); and 'sandbox'
# is omitted because it would need allow-scripts/allow-same-origin to run the
# SPA at all, which would defeat its isolation for a same-origin document.
_CSP_DOCUMENT = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
_CSP_EXEMPT_PATHS = frozenset({"/docs", "/docs/", "/redoc", "/openapi.json"})


def _error_body(exc: Exception) -> dict[str, Any]:
    """Strip the internal status field out of the core error representation."""
    payload = error_to_response(exc)["error"]
    return {
        "code": str(payload["code"]),
        "message": str(payload["message"]),
        "details": dict(payload.get("details") or {}),
    }


async def _send_json(
    send: Send,
    status: int,
    body: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> None:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(raw)).encode("ascii")),
    ]
    for key, value in (extra_headers or {}).items():
        headers.append((key.lower().encode("ascii"), str(value).encode("latin-1")))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": raw})


class RequestContextMiddleware:
    """Accept/generate a request id, bind it to logs and add timing headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get("x-request-id", "")
        request_id = supplied if _REQUEST_ID_RE.fullmatch(supplied) else new_request_id()
        token = _request_id.set(request_id)  # capture a reset token for this task
        set_request_id(request_id)  # bind the logging contextvar via the public helper
        started = time.perf_counter()
        status = 500

        async def send_with_headers(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000.0:.3f}"
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            logger.info(
                "http request completed",
                extra={
                    "method": str(scope.get("method", "")),
                    "path": str(scope.get("path", "")),
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "request_id": request_id,
                },
            )
            _request_id.reset(token)


class BodySizeLimitMiddleware:
    """Reject oversized HTTP bodies early, with bounded buffering when needed."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max(1, int(max_bytes))

    async def _reject(self, send: Send) -> None:
        exc = PayloadTooLargeError(
            "request body exceeds the configured upload size limit",
            details={"limit_bytes": self.max_bytes},
        )
        await _send_json(send, exc.status_code, {"error": _error_body(exc)})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = Headers(scope=scope).get("content-length")
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            await self._reject(send)
            return

        if length is not None and length.isdigit():
            await self.app(scope, receive, send)
            return

        # No usable Content-Length: buffer at most ``max_bytes`` plus one ASGI
        # chunk, then replay it.  Never grow the buffer without a ceiling.
        buffered: list[Message] = []
        total = 0
        too_large = False
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                buffered.append(message)
                break
            if message["type"] != "http.request":
                continue
            buffered.append(message)
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                too_large = True
                break
            if not message.get("more_body", False):
                break
        if too_large:
            await self._reject(send)
            return

        index = 0

        async def replay() -> Message:
            nonlocal index
            if index < len(buffered):
                message = buffered[index]
                index += 1
                return message
            return await receive()

        await self.app(scope, replay, send)


class SecurityHeadersMiddleware:
    """Baseline security headers; strict CSP except on Swagger's own pages."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                # Swagger's own pages stay CSP-free: they load CDN assets and
                # an inline bootstrap.  Everywhere else the CSP follows the
                # response type, since one app serves both JSON and the SPA.
                if str(scope.get("path", "")) not in _CSP_EXEMPT_PATHS:
                    content_type = headers.get("content-type", "").lower()
                    csp = _CSP_DOCUMENT if content_type.startswith("text/html") else _CSP
                    headers["Content-Security-Policy"] = csp
            await send(message)

        await self.app(scope, receive, send_with_headers)


class RateLimitMiddleware:
    """Per-hashed-IP token bucket for the two mutating v1 endpoints."""

    def __init__(
        self,
        app: ASGIApp,
        paths: frozenset[str] = _RATE_LIMITED_PATHS,
    ) -> None:
        self.app = app
        self.paths = paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or str(scope.get("path", "")) not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        state = getattr(scope["app"].state, "nexora", None)
        limiter = getattr(state, "rate_limiter", None)
        settings = getattr(state, "settings", None)
        if limiter is None or settings is None:
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        key = hash_ip(
            request.client.host if request.client else "unknown",
            f"{settings.app_name}:{settings.api_base_url}",
        )
        if limiter.check(key):
            await self.app(scope, receive, send)
            return

        refill = float(getattr(limiter, "refill_per_sec", 0.0) or 0.0)
        retry_after = max(1, math.ceil(1.0 / refill)) if refill > 0 else 60
        await _send_json(
            send,
            429,
            {
                "error": {
                    "code": "rate_limited",
                    "message": "Too many requests. Please retry later.",
                    "details": {"retry_after_s": retry_after},
                }
            },
            {"Retry-After": str(retry_after)},
        )


__all__ = [
    "BodySizeLimitMiddleware",
    "RateLimitMiddleware",
    "RequestContextMiddleware",
    "SecurityHeadersMiddleware",
]
