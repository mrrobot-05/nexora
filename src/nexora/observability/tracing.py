"""Per-query tracing: spans, a bounded trace store and node instrumentation.

Timing uses ``time.monotonic()`` throughout; recording never raises into the
request path (disk or serialization failures are logged and swallowed).
"""

from __future__ import annotations

import functools
import json
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from nexora.core.logging import _request_id, get_logger, get_request_id

logger = get_logger(__name__)
RING_SIZE = 100
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]")

_active_recorder: ContextVar[TraceRecorder | None] = ContextVar(
    "nexora_active_trace_recorder", default=None
)


class Span(BaseModel):
    """One timed operation inside a trace. Timestamps are monotonic seconds."""

    name: str
    started_at: float
    ended_at: float
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error"] = "ok"
    error: str | None = None


class _SpanContext:
    """Context manager returned by :meth:`TraceRecorder.span`."""

    def __init__(self, recorder: TraceRecorder, name: str, **attributes: Any) -> None:
        self._recorder = recorder
        self._name = name
        self._attributes = attributes
        self._started = 0.0
        self._parent_token: Any = None
        self._finished = False

    def _begin(self) -> None:
        self._started = time.monotonic()
        parent = _active_span.get()
        if parent is not None:
            self._attributes = {"parent": parent, **self._attributes}
        self._parent_token = _active_span.set(self._name)

    def _end(self, status: Literal["ok", "error"], error: str | None) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            ended = time.monotonic()
            duration = max(0.0, (ended - self._started) * 1000.0)
            attributes = dict(self._attributes)
            self._recorder._append(
                Span(
                    name=self._name,
                    started_at=self._started,
                    ended_at=ended,
                    duration_ms=round(duration, 4),
                    attributes=attributes,
                    status=status,
                    error=error,
                )
            )
        except Exception as exc:  # pragma: no cover - tracing must never fail a request
            logger.warning("failed to record span %s: %s", self._name, exc)
        finally:
            if self._parent_token is not None:
                # pragma: no cover - only fails across unrelated contexts
                with suppress(ValueError, RuntimeError):
                    _active_span.reset(self._parent_token)

    def __enter__(self) -> _SpanContext:
        self._begin()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._end("error" if exc_type is not None else "ok", str(exc) if exc else None)
        return False  # propagate the caller's exception; we only swallow our own

    async def __aenter__(self) -> _SpanContext:
        self._begin()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)


_active_span: ContextVar[str | None] = ContextVar("nexora_active_span", default=None)


class TraceRecorder:
    """Collect spans for one trace id. Safe to share across threads."""

    def __init__(self, trace_id: str, *, enabled: bool = True) -> None:
        self.trace_id = str(trace_id)
        self.enabled = bool(enabled)
        self._spans: list[Span] = []
        self._lock = threading.RLock()

    def span(self, name: str, **attributes: Any) -> _SpanContext:
        """Return a context manager usable with both ``with`` and ``async with``."""
        return _SpanContext(self, name, **attributes)

    def record(
        self,
        name: str,
        *,
        duration_ms: float = 0.0,
        attributes: Mapping[str, Any] | None = None,
        status: Literal["ok", "error"] = "ok",
        error: str | None = None,
        **extra: Any,
    ) -> None:
        """Record an already-timed operation (no context manager needed)."""
        if not self.enabled:
            return
        attrs = {**(dict(attributes) if attributes else {}), **extra}
        parent = _active_span.get()
        if parent is not None:
            attrs.setdefault("parent", parent)
        started = time.monotonic()
        self._append(
            Span(
                name=name,
                started_at=started,
                ended_at=started,
                duration_ms=max(0.0, float(duration_ms)),
                attributes=attrs,
                status=status,
                error=error,
            )
        )

    def _append(self, span: Span) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._spans.append(span)

    @property
    def spans(self) -> list[Span]:
        """Snapshot of recorded spans in completion order."""
        with self._lock:
            return list(self._spans)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation consumed by :class:`TraceStore`."""
        with self._lock:
            spans = [json.loads(span.model_dump_json()) for span in self._spans]
        return {
            "trace_id": self.trace_id,
            "created_at": datetime.now(UTC).isoformat(),
            "span_count": len(spans),
            "total_ms": round(sum(span["duration_ms"] for span in spans), 4),
            "spans": spans,
        }

    def summary(self) -> dict[str, Any]:
        """Compact view: span count, total time and the three slowest spans."""
        spans = self.spans
        slowest = sorted(spans, key=lambda span: span.duration_ms, reverse=True)[:3]
        return {
            "trace_id": self.trace_id,
            "span_count": len(spans),
            "total_ms": round(sum(span.duration_ms for span in spans), 4),
            "slowest": [
                {"name": span.name, "duration_ms": round(span.duration_ms, 4)}
                for span in slowest
            ],
        }


class TraceStore:
    """Write trace JSON to ``settings.trace_dir`` with a bounded memory ring."""

    def __init__(self, settings: Any) -> None:
        self._persistence_ok = True
        try:
            self.trace_dir = Path(settings.trace_dir)
        except Exception as exc:  # e.g. trace_dir is a file; mkdir fails
            logger.warning("trace_dir unavailable, disabling persistence: %s", exc)
            self.trace_dir = Path("data") / "traces"
            self._persistence_ok = False
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recent: deque[str] = deque(maxlen=RING_SIZE)
        self._lock = threading.RLock()

    @staticmethod
    def _filename(trace_id: str) -> str:
        safe = _UNSAFE_FILENAME_RE.sub("_", str(trace_id)).strip("._") or "trace"
        return f"{safe}.json"

    def save(self, trace: Any) -> bool:
        """Persist a :class:`TraceRecorder` (or trace dict). Never raises."""
        if not self._persistence_ok:
            return False
        try:
            if isinstance(trace, TraceRecorder):
                trace_id, data = trace.trace_id, trace.to_dict()
            elif isinstance(trace, Mapping) and "trace_id" in trace:
                trace_id, data = str(trace["trace_id"]), dict(trace)
            else:
                raise TypeError("expected a TraceRecorder or trace dict")
            path = self.trace_dir / self._filename(trace_id)
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            with self._lock:
                self._cache[trace_id] = data
                self._cache.move_to_end(trace_id)
                self._recent.append(trace_id)
                while len(self._cache) > RING_SIZE:
                    stale = next(iter(self._cache))
                    del self._cache[stale]
            return True
        except Exception as exc:  # disk full, read-only FS, bad path, ...
            logger.warning("could not persist trace: %s", exc)
            return False

    def get(self, trace_id: str) -> dict[str, Any] | None:
        """Return a trace from memory or disk; ``None`` when unavailable."""
        with self._lock:
            cached = self._cache.get(trace_id)
            if cached is not None:
                return cached
        try:
            path = self.trace_dir / self._filename(trace_id)
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                with self._lock:
                    self._cache[trace_id] = data
                return data
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("could not read trace %s: %s", trace_id, exc)
        return None

    def list_recent(self, n: int = 10) -> list[dict[str, Any]]:
        """Return up to *n* most recently saved traces, newest first."""
        with self._lock:
            ids = list(self._recent)[::-1][: max(0, n)]
        return [data for trace_id in ids if (data := self.get(trace_id)) is not None]

    def prune(self, older_than_hours: float = 24) -> int:
        """Delete trace files older than the cutoff; return the deletion count."""
        cutoff = time.time() - max(0.0, float(older_than_hours)) * 3600
        removed = 0
        try:
            for path in self.trace_dir.glob("*.json"):
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    continue
        except OSError as exc:
            logger.warning("could not prune traces: %s", exc)
        with self._lock:
            for trace_id, data in list(self._cache.items()):
                timestamp = data.get("created_at", "")
                try:
                    created = datetime.fromisoformat(timestamp).timestamp()
                except (TypeError, ValueError):
                    continue
                if created < cutoff:
                    del self._cache[trace_id]
        return removed


_F = TypeVar("_F", bound=Callable[..., Any])


def get_active_recorder() -> TraceRecorder | None:
    """Return the recorder bound by :func:`request_context`, if any."""
    return _active_recorder.get()


def set_active_recorder(recorder: TraceRecorder | None) -> Any:
    """Bind *recorder* for the current context (returns a reset token)."""
    return _active_recorder.set(recorder)


def reset_active_recorder(token: Any) -> None:
    """Restore the recorder binding using a token from :func:`set_active_recorder`."""
    _active_recorder.reset(token)


def timed_node(name: str) -> Callable[[_F], _F]:
    """Instrument an async LangGraph node and record a span.

    The decorated node receives ``state`` and returns a partial state dict.
    ``result["metrics"][name]`` is set to the node's duration in milliseconds,
    copying the caller's metrics mapping instead of mutating it. Exceptions are
    recorded as error spans and re-raised unchanged.
    """

    def decorator(node: _F) -> _F:
        @functools.wraps(node)
        async def wrapper(state: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
            trace_id = (
                state.get("trace_id", "unknown")
                if isinstance(state, Mapping)
                else getattr(state, "trace_id", "unknown")
            ) or "unknown"
            recorder = get_active_recorder() or TraceRecorder(str(trace_id))
            started = time.monotonic()
            try:
                result = await node(state, *args, **kwargs)
            except Exception as exc:
                recorder.record(
                    name,
                    duration_ms=(time.monotonic() - started) * 1000.0,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            duration = max(0.0, (time.monotonic() - started) * 1000.0)
            recorder.record(name, duration_ms=duration, status="ok")
            previous = (
                state.get("metrics", {}) if isinstance(state, Mapping)
                else getattr(state, "metrics", {})
            ) or {}
            metrics = dict(previous)
            metrics[name] = round(duration, 4)
            output = dict(result) if isinstance(result, Mapping) else {}
            output["metrics"] = metrics
            return output

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def request_context(trace_id: str) -> Any:
    """Bind the trace id to logging and expose a recorder for the request."""
    previous_id = get_request_id()
    token = _request_id.set(trace_id)
    recorder_token = _active_recorder.set(TraceRecorder(trace_id))
    try:
        yield trace_id
    finally:
        _active_recorder.reset(recorder_token)
        if previous_id is not None:
            _request_id.set(previous_id)
        else:
            _request_id.reset(token)


__all__ = [
    "RING_SIZE",
    "Span",
    "TraceRecorder",
    "TraceStore",
    "get_active_recorder",
    "request_context",
    "reset_active_recorder",
    "set_active_recorder",
    "timed_node",
]
