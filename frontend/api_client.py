"""Streamlit-free, typed HTTP client for the Nexora FastAPI backend.

The UI depends on this module only: no ``nexora`` import and no Streamlit import
live here, so the transport layer can be unit-tested with ``respx`` and reused
outside Streamlit. Every response is decoded into plain dicts or the small
dataclasses defined below; unknown fields are ignored and missing fields get
safe defaults because the UI must survive a partially populated API.
"""

from __future__ import annotations

import mimetypes
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_S = 120.0
RETRY_BACKOFF_S = 0.3
API_V1 = "/api/v1"
TERMINAL_EVAL_STATUSES = frozenset({"complete", "completed", "failed", "error"})

Sleeper = Callable[[float], None]
Clock = Callable[[], float]


class ApiError(Exception):
    """A uniform error for HTTP failures, transport failures and timeouts."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.details: Any = {} if details is None else details
        super().__init__(f"{self.code} ({self.status_code}): {self.message}")


def _as_mapping(value: Any) -> dict[str, Any]:
    """Best-effort conversion of a JSON object, dataclass or attribute bag."""
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        try:
            return _as_mapping(value.to_dict())
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return {}
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return []


def _number(value: Any, default: int | float = 0) -> int | float:
    try:
        if value is None:
            return default
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if isinstance(default, int):
        return int(numeric)
    return numeric


@dataclass
class Document:
    """Mirror of ``DocumentMeta`` without importing backend code."""

    doc_id: str = ""
    filename: str = ""
    sha256: str = ""
    mime: str = ""
    size_bytes: int = 0
    pages: int = 0
    chunks: int = 0
    status: str = "pending"
    created_at: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> Document:
        d = _as_mapping(data)
        return cls(
            doc_id=str(d.get("doc_id") or ""),
            filename=str(d.get("filename") or ""),
            sha256=str(d.get("sha256") or ""),
            mime=str(d.get("mime") or ""),
            size_bytes=int(_number(d.get("size_bytes"))),
            pages=int(_number(d.get("pages"))),
            chunks=int(_number(d.get("chunks"))),
            status=str(d.get("status") or "pending"),
            created_at=str(d.get("created_at") or ""),
            tags=[str(tag) for tag in _as_list(d.get("tags"))],
        )


@dataclass
class Citation:
    """Mirror of the API's numbered source reference."""

    index: int = 0
    chunk_id: str = ""
    doc_id: str = ""
    filename: str = ""
    page: int | None = None
    quote: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> Citation:
        d = _as_mapping(data)
        page = d.get("page")
        return cls(
            index=int(_number(d.get("index"))),
            chunk_id=str(d.get("chunk_id") or ""),
            doc_id=str(d.get("doc_id") or ""),
            filename=str(d.get("filename") or ""),
            page=None if page is None else int(_number(page)),
            quote=str(d.get("quote") or ""),
        )


@dataclass
class QueryResult:
    """Mirror of ``QueryResponse``; ``validation`` stays a plain dict."""

    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    validation: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    latency_ms: float = 0.0
    degraded: bool = False

    @classmethod
    def from_dict(cls, data: Any) -> QueryResult:
        d = _as_mapping(data)
        return cls(
            answer=str(d.get("answer") or ""),
            citations=[Citation.from_dict(item) for item in _as_list(d.get("citations"))],
            confidence=float(_number(d.get("confidence"), 0.0)),
            abstained=bool(d.get("abstained", False)),
            validation=_as_mapping(d.get("validation")),
            trace_id=str(d.get("trace_id") or ""),
            latency_ms=float(_number(d.get("latency_ms"), 0.0)),
            degraded=bool(d.get("degraded", False)),
        )


@dataclass
class SystemInfo:
    """Mirror of ``GET /api/v1/system/info``."""

    app: str = ""
    version: str = ""
    environment: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    providers: list[dict[str, Any]] = field(default_factory=list)
    index: dict[str, Any] = field(default_factory=dict)
    storage: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> SystemInfo:
        d = _as_mapping(data)
        return cls(
            app=str(d.get("app") or ""),
            version=str(d.get("version") or ""),
            environment=str(d.get("environment") or ""),
            settings=_as_mapping(d.get("settings")),
            providers=[_as_mapping(item) for item in _as_list(d.get("providers"))],
            index=_as_mapping(d.get("index")),
            storage=_as_mapping(d.get("storage")),
        )


@dataclass
class TraceSummary:
    """One row of ``GET /api/v1/traces``."""

    trace_id: str = ""
    query: str = ""
    abstained: bool = False
    confidence: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    model: str = ""
    created_at: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> TraceSummary:
        d = _as_mapping(data)
        return cls(
            trace_id=str(d.get("trace_id") or ""),
            query=str(d.get("query") or ""),
            abstained=bool(d.get("abstained", False)),
            confidence=float(_number(d.get("confidence"), 0.0)),
            latency_ms=float(_number(d.get("latency_ms"), 0.0)),
            provider=str(d.get("provider") or ""),
            model=str(d.get("model") or ""),
            created_at=str(d.get("created_at") or ""),
        )


@dataclass
class EvalRun:
    """One row of ``GET /api/v1/evaluation/runs``."""

    run_id: str = ""
    name: str = ""
    dataset: str = ""
    cases: int = 0
    created_at: str = ""
    duration_ms: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> EvalRun:
        d = _as_mapping(data)
        return cls(
            run_id=str(d.get("run_id") or ""),
            name=str(d.get("name") or ""),
            dataset=str(d.get("dataset") or ""),
            cases=int(_number(d.get("cases"))),
            created_at=str(d.get("created_at") or ""),
            duration_ms=float(_number(d.get("duration_ms"), 0.0)),
            metrics=_as_mapping(d.get("metrics")),
        )


class NexoraClient:
    """Persistent httpx client mirroring the v1 HTTP contract.

    ``sleep`` and ``clock`` are injectable so retry/backoff and evaluation
    polling can be tested without waiting. Only idempotent GETs are retried
    (once, after 0.3 s); POST and DELETE are never replayed automatically.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        api_key: str | None = None,
        *,
        sleep: Sleeper | None = None,
        clock: Clock | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        resolved = base_url or os.getenv("NEXORA_API_BASE_URL") or DEFAULT_BASE_URL
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self._sleep: Sleeper = sleep or time.sleep
        self._clock: Clock = clock or time.monotonic
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "nexora-frontend/0.1",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = client or httpx.Client(
            base_url=self.base_url, timeout=self.timeout, headers=headers
        )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> NexoraClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- transport ---------------------------------------------------------

    def _connection_message(self) -> str:
        return (
            f"Cannot reach the Nexora API at {self.base_url}. Is uvicorn running? "
            "Start it with `make dev` (or `uvicorn nexora.api.app:app`)."
        )

    @staticmethod
    def _fallback_code(status_code: int) -> str:
        return f"http_{status_code}"

    @staticmethod
    def _fallback_message(response: httpx.Response) -> str:
        body = (response.text or "").strip()
        return (
            (body[:300] + "...")
            if len(body) > 300
            else (body or response.reason_phrase or "HTTP error")
        )

    def _raise_for_error(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        status = response.status_code
        payload: Any = None
        try:
            payload = response.json()
        except ValueError:
            payload = None

        envelope = payload.get("error") if isinstance(payload, Mapping) else None
        if isinstance(envelope, Mapping):
            code = str(envelope.get("code") or self._fallback_code(status))
            message = str(envelope.get("message") or self._fallback_message(response))
            details = envelope.get("details", {})
        elif isinstance(payload, Mapping) and "detail" in payload:
            # FastAPI's built-in validation/auth errors do not use the envelope.
            code = "validation_error" if status == 422 else self._fallback_code(status)
            detail = payload.get("detail")
            message = str(detail) if detail else self._fallback_message(response)
            details = {"detail": detail}
        else:
            code = self._fallback_code(status)
            message = self._fallback_message(response)
            details = {}
        raise ApiError(status, code, message, details)

    @staticmethod
    def _decode(response: httpx.Response) -> Any:
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError(
                response.status_code,
                "invalid_json",
                f"The Nexora API returned a non-JSON response (HTTP {response.status_code}).",
                {"body": response.text[:500]},
            ) from exc

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        attempts = 2 if method.upper() == "GET" else 1
        for attempt in range(attempts):
            try:
                response = self._client.request(method, url, **kwargs)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt + 1 >= attempts:
                    raise ApiError(
                        0,
                        "connection_error",
                        self._connection_message(),
                        {"url": url, "cause": str(exc), "hint": "make dev"},
                    ) from exc
                self._sleep(RETRY_BACKOFF_S)
            except httpx.RequestError as exc:
                raise ApiError(
                    0,
                    "request_error",
                    f"Request to {url} failed: {exc}",
                    {"url": url},
                ) from exc
            else:
                self._raise_for_error(response)
                return self._decode(response)
        raise ApiError(0, "connection_error", self._connection_message())  # pragma: no cover

    @staticmethod
    def _normalise_tags(tags: str | list[str] | None) -> str:
        if tags is None:
            return ""
        values = [tags] if isinstance(tags, str) else _as_list(tags)
        return ",".join(str(value).strip() for value in values if str(value).strip())

    # -- system ------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """GET /health."""
        return _as_mapping(self._request("GET", "/health"))

    def system_info(self) -> SystemInfo:
        """GET /api/v1/system/info."""
        return SystemInfo.from_dict(self._request("GET", f"{API_V1}/system/info"))

    def system_stats(self) -> dict[str, Any]:
        """GET /api/v1/system/stats."""
        return _as_mapping(self._request("GET", f"{API_V1}/system/stats"))

    # -- documents ---------------------------------------------------------

    def list_documents(self) -> list[Document]:
        """GET /api/v1/documents → list of Document rows."""
        payload = _as_mapping(self._request("GET", f"{API_V1}/documents"))
        return [Document.from_dict(item) for item in _as_list(payload.get("items"))]

    def upload_document(
        self,
        path_or_bytes: str | Path | bytes | bytearray,
        filename: str | None = None,
        tags: str | list[str] | None = None,
    ) -> dict[str, Any]:
        """POST /api/v1/documents as multipart form data.

        ``path_or_bytes`` is either a local path or raw bytes; ``filename``
        defaults to the path's basename (or ``upload.bin`` for raw bytes) and
        is reduced to a basename so no local path leaks to the API.
        """
        if isinstance(path_or_bytes, (str, Path)):
            path = Path(path_or_bytes)
            content = path.read_bytes()
            filename = filename or path.name
        elif isinstance(path_or_bytes, (bytes, bytearray)):
            content = bytes(path_or_bytes)
            filename = filename or "upload.bin"
        else:
            raise TypeError("path_or_bytes must be a path or bytes")

        safe_name = Path(str(filename)).name
        mime = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        tag_string = self._normalise_tags(tags)
        files: dict[str, tuple[str, bytes, str]] = {"file": (safe_name, content, mime)}
        data: dict[str, str] = {"tags": tag_string} if tag_string else {}
        return _as_mapping(self._request("POST", f"{API_V1}/documents", files=files, data=data))

    def get_document(self, doc_id: str) -> Document:
        """GET /api/v1/documents/{doc_id}."""
        path = f"{API_V1}/documents/{quote(str(doc_id), safe='')}"
        return Document.from_dict(self._request("GET", path))

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """DELETE /api/v1/documents/{doc_id}."""
        path = f"{API_V1}/documents/{quote(str(doc_id), safe='')}"
        return _as_mapping(self._request("DELETE", path))

    def list_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """GET /api/v1/documents/{doc_id}/chunks → list of Chunk dicts."""
        path = f"{API_V1}/documents/{quote(str(doc_id), safe='')}/chunks"
        payload = _as_mapping(self._request("GET", path))
        return [_as_mapping(item) for item in _as_list(payload.get("items"))]

    # -- query and traces --------------------------------------------------

    def query(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> QueryResult:
        """POST /api/v1/query with the complete (non-streaming) response."""
        body: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "doc_ids": doc_ids,
        }
        return QueryResult.from_dict(self._request("POST", f"{API_V1}/query", json=body))

    def list_traces(self, limit: int = 20) -> list[TraceSummary]:
        """GET /api/v1/traces?limit=N."""
        payload = _as_mapping(self._request("GET", f"{API_V1}/traces", params={"limit": limit}))
        return [TraceSummary.from_dict(item) for item in _as_list(payload.get("items"))]

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        """GET /api/v1/traces/{trace_id} (full graph/validation detail)."""
        path = f"{API_V1}/traces/{quote(str(trace_id), safe='')}"
        return _as_mapping(self._request("GET", path))

    # -- evaluation --------------------------------------------------------

    def list_eval_runs(self) -> list[EvalRun]:
        """GET /api/v1/evaluation/runs."""
        payload = _as_mapping(self._request("GET", f"{API_V1}/evaluation/runs"))
        return [EvalRun.from_dict(item) for item in _as_list(payload.get("items"))]

    def run_eval(self, name: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """POST /api/v1/evaluation/run → accepted run id (never retried)."""
        body: dict[str, Any] = {"name": name, "limit": limit}
        return _as_mapping(self._request("POST", f"{API_V1}/evaluation/run", json=body))

    def get_eval_run(self, run_id: str) -> dict[str, Any]:
        """GET /api/v1/evaluation/runs/{run_id}."""
        path = f"{API_V1}/evaluation/runs/{quote(str(run_id), safe='')}"
        return _as_mapping(self._request("GET", path))

    def wait_for_eval(
        self,
        run_id: str,
        poll_s: float = 1.0,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        """Poll ``get_eval_run`` until terminal status or deadline.

        Time is tracked both by the injectable clock and by accumulated sleep
        intervals, so an instant test sleeper cannot produce an infinite loop.
        """
        poll_s = max(float(poll_s), 0.01)
        start = self._clock()
        virtual_elapsed = 0.0
        last: dict[str, Any] = {}
        while True:
            last = self.get_eval_run(run_id)
            status = str(last.get("status") or "").strip().lower()
            if status in TERMINAL_EVAL_STATUSES:
                return last
            real_elapsed = float(self._clock() - start)
            if max(real_elapsed, virtual_elapsed) >= timeout_s:
                raise ApiError(
                    0,
                    "timeout",
                    f"Evaluation run {run_id} did not finish within {timeout_s:g}s "
                    f"(last status: {status or 'unknown'}).",
                    {"run_id": run_id, "status": status, "result": last},
                )
            self._sleep(poll_s)
            virtual_elapsed += poll_s


__all__ = [
    "API_V1",
    "DEFAULT_BASE_URL",
    "ApiError",
    "Citation",
    "Document",
    "EvalRun",
    "NexoraClient",
    "QueryResult",
    "SystemInfo",
    "TraceSummary",
]
