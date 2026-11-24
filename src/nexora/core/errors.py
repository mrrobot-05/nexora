"""Application error taxonomy.

Every expected failure maps to a :class:`NexoraError` subclass carrying a stable
``code``, an HTTP ``status_code`` and structured ``details``. The API layer turns
these into JSON responses via :func:`error_to_response`.
"""

from __future__ import annotations

from typing import Any


class NexoraError(Exception):
    """Base class for all expected Nexora errors."""

    default_code: str = "nexora_error"
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}
        self.code = code or self.default_code

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this error."""
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
            "status_code": self.status_code,
        }

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ValidationError(NexoraError):
    default_code = "validation_error"
    status_code = 422


class NotFoundError(NexoraError):
    default_code = "not_found"
    status_code = 404


class UnsupportedFileError(NexoraError):
    default_code = "unsupported_file"
    status_code = 415


class PayloadTooLargeError(NexoraError):
    default_code = "payload_too_large"
    status_code = 413


class ProviderUnavailableError(NexoraError):
    default_code = "provider_unavailable"
    status_code = 503


class RateLimitedError(NexoraError):
    default_code = "rate_limited"
    status_code = 429


class IngestionError(NexoraError):
    default_code = "ingestion_error"
    status_code = 422


class EvaluationError(NexoraError):
    default_code = "evaluation_error"
    status_code = 500


class SecurityError(NexoraError):
    default_code = "security_error"
    status_code = 400


def error_to_response(exc: Exception) -> dict[str, Any]:
    """Build the JSON error body for an exception.

    Known :class:`NexoraError` instances keep their code/status/details; any
    other exception is reported as a generic internal error without leaking
    its message to the client.
    """
    if isinstance(exc, NexoraError):
        return {"error": exc.to_dict()}
    return {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
            "details": {},
            "status_code": 500,
        }
    }
