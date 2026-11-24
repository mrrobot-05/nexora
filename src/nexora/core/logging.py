"""Structured logging for Nexora using only the standard library.

``configure_logging`` is idempotent: calling it repeatedly replaces Nexora's own
handler instead of adding duplicates. Every emitted record carries the current
``request_id`` from a context variable, injected by a logging filter attached to
the handler, plus any ``extra=`` fields supplied by the caller.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_request_id: ContextVar[str | None] = ContextVar("nexora_request_id", default=None)

# Attributes present on every LogRecord that should not be copied as "extra" fields.
_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
    "request_id",
}

_NOISY_LOGGERS = ("httpx", "chromadb", "urllib3")


def set_request_id(request_id: str | None = None) -> str:
    """Set the request/trace id for the current context and return it.

    When no value is given a fresh, URL-safe id is generated.
    """
    if request_id is None:
        from nexora.core.ids import new_request_id

        request_id = new_request_id()
    _request_id.set(request_id)
    return request_id


def get_request_id() -> str | None:
    """Return the request id for the current context, or ``None``."""
    return _request_id.get()


class RequestIdFilter(logging.Filter):
    """Attach the current request id to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record on a single line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable single-line fallback formatter."""

    def format(self, record: logging.LogRecord) -> str:
        base = (
            f"{datetime.fromtimestamp(record.created, tz=UTC).isoformat()} "
            f"{record.levelname:<8} {record.name} "
            f"[request_id={getattr(record, 'request_id', '-')}] {record.getMessage()}"
        )
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def configure_logging(level: str = "INFO", json_output: bool = True) -> logging.Logger:
    """Configure the root logger. Safe to call more than once.

    Repeated calls replace the handler installed by this function, so log
    records are never duplicated. Third-party noisy loggers are quieted.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))

    for handler in list(root.handlers):
        if getattr(handler, "_nexora_handler", False):
            root.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if json_output else TextFormatter())
    handler.addFilter(RequestIdFilter())
    handler._nexora_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)

    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (call :func:`configure_logging` once at startup)."""
    return logging.getLogger(name)
