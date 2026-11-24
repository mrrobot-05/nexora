"""Provider-agnostic LLM protocol and shared HTTP machinery.

See :mod:`docs/ARCHITECTURE.md` §4 for the frozen public contract.  This module
owns the data models, the typed provider error taxonomy and :class:`BaseHTTPProvider`,
which contains everything that is common to the four real HTTP providers (client
lifetime, timeouts, status-to-error mapping, latency measurement and token-usage
extraction).  Concrete adapters in :mod:`nexora.llm.providers` only define how a
request is built and how a successful body is parsed.

No vendor SDK is used: every provider speaks plain HTTP through ``httpx``.
"""

from __future__ import annotations

import email.utils
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from nexora.config import Settings, get_settings
from nexora.core.errors import NexoraError, ProviderUnavailableError
from nexora.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data contract (frozen by docs/ARCHITECTURE.md §4)
# ---------------------------------------------------------------------------


class Usage(BaseModel):
    """Token accounting for a single completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens billed for the call."""
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    """Normalized response returned by every :class:`ChatProvider`."""

    text: str
    model: str
    provider: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    raw: Any = None
    cached: bool = False
    #: True when this answer came from a last-resort mock after a real provider
    #: failed.  The graph must abstain rather than present such text as grounded.
    degraded: bool = False


class Message(BaseModel):
    """One chat message in OpenAI-style role/content form."""

    role: Literal["system", "user", "assistant"]
    content: str


@runtime_checkable
class ChatProvider(Protocol):
    """Structural contract implemented by all adapters, including the mock."""

    name: str
    supports_json: bool

    def is_available(self) -> bool:
        """Whether this provider can be used in the current environment."""
        ...

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: str | None = None,
    ) -> LLMResponse:
        """Complete a chat conversation."""
        ...


# ---------------------------------------------------------------------------
# Typed provider errors
# ---------------------------------------------------------------------------


class ProviderError(NexoraError):
    """Base class for every provider failure.

    Carries the provider name, the HTTP status (when there was one) and a
    parsed ``Retry-After`` value in seconds, so the router can make informed
    fallback decisions without string-matching provider messages.
    """

    default_code = "provider_error"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        status_code: int | None = None,
        retry_after_s: float | None = None,
        details: dict[str, Any] | None = None,
        code: str | None = None,
    ) -> None:
        payload: dict[str, Any] = dict(details or {})
        payload.setdefault("provider", provider)
        if status_code is not None:
            payload.setdefault("status_code", status_code)
        if retry_after_s is not None:
            payload.setdefault("retry_after_s", retry_after_s)
        super().__init__(message, details=payload, code=code)
        self.provider = provider
        self.status_code = status_code  # type: ignore[assignment]
        self.retry_after_s = retry_after_s


class ProviderAuthError(ProviderError):
    """401/403 (or an explicit invalid-key body): never retry, fall through."""

    default_code = "provider_auth"
    status_code = 401
    retryable = False


class ProviderRateLimitError(ProviderError):
    """429: honour ``retry_after_s`` and immediately try the next provider."""

    default_code = "provider_rate_limit"
    status_code = 429
    retryable = False


class ProviderTimeoutError(ProviderError):
    """A per-call timeout: retryable with bounded exponential backoff."""

    default_code = "provider_timeout"
    retryable = True


class ProviderServerError(ProviderError):
    """5xx (and connection failures): retryable with bounded backoff."""

    default_code = "provider_server_error"
    status_code = 500
    retryable = True


class ProviderResponseError(ProviderError):
    """Malformed/unusable response body or a blocked generation: do not retry blindly."""

    default_code = "provider_response_error"
    retryable = False

    def __init__(self, *args: Any, partial_text: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # A truncated generation can still carry usable text; expose it without
        # pretending the call fully succeeded.
        self.partial_text = partial_text
        if partial_text is not None:
            self.details.setdefault("partial_text", partial_text)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def truncate_for_log(text: str, n: int = 200) -> str:
    """Return a shortened, single-line representation safe for INFO logging.

    Prompts frequently contain untrusted document text and personal data; never
    log a full prompt.  The caller can log a longer excerpt explicitly at DEBUG.
    """
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= n:
        return collapsed
    return collapsed[: max(0, n - 3)] + "..."


_AUTH_BODY_HINTS = (
    "api_key_invalid",
    "invalid_api_key",
    "invalid api key",
    "invalid_api key",
    "api key not valid",
    "api key expired",
    "permission_denied",
    "unauthorized",
    "authentication",
    "expired key",
    "sk-",
)


def _body_error_text(body: Any) -> str:
    """Flatten an error body into a lowercase string for conservative checks."""
    if not isinstance(body, dict):
        return ""
    return json.dumps(body, ensure_ascii=False, default=str).lower()


def _is_auth_failure(body: Any) -> bool:
    return any(hint in _body_error_text(body) for hint in _AUTH_BODY_HINTS)


def _coerce_int(value: Any) -> int:
    """Parse token counts defensively (some proxies send numeric strings)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _parse_retry_after(value: Any) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP-date)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return float(text)
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    try:
        import datetime as _dt

        now = _dt.datetime.now(tz=when.tzinfo or _dt.UTC)
        return max(0.0, (when - now).total_seconds())
    except (TypeError, ValueError):
        return None


_RETRY_DELAY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|seconds)?\b", re.I)


def _parse_retry_delay(value: Any) -> float | None:
    """Parse Gemini's ``retryDelay`` strings such as ``"12s"`` or ``"500ms"``."""
    if value is None:
        return None
    match = _RETRY_DELAY_RE.search(str(value))
    if not match:
        return None
    amount = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    return max(0.0, amount / 1000.0 if unit == "ms" else amount)


def _find_retry_delay(body: Any) -> float | None:
    """Search common error-body locations for a provider-supplied retry delay."""
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    candidates: list[Any] = []
    if isinstance(error, dict):
        candidates.extend(
            [
                error.get("retryDelay"),
                error.get("retry_delay"),
                error.get("retry_after_s"),
                error.get("retry_after"),
                error.get("parameters", {}).get("retryDelay")
                if isinstance(error.get("parameters"), dict)
                else None,
            ]
        )
        details = error.get("details")
        if isinstance(details, list):
            for item in details:
                if isinstance(item, dict):
                    candidates.extend(
                        [item.get("retryDelay"), item.get("retry_delay"), item.get("retry_after")]
                    )
        elif isinstance(details, dict):
            candidates.append(details.get("retryDelay"))
    candidates.extend([body.get("retryDelay"), body.get("retry_after_s")])
    for candidate in candidates:
        parsed = _parse_retry_delay(candidate)
        if parsed is not None:
            return parsed
    return None


# ---------------------------------------------------------------------------
# Shared HTTP base class
# ---------------------------------------------------------------------------


class BaseHTTPProvider(ABC):
    """Common implementation for providers that use an OpenAI-like HTTP API.

    Subclasses set ``name``, ``supports_json`` and the endpoint/model attributes,
    then implement :meth:`_build_request` and :meth:`_parse_response`.  A single
    :class:`httpx.AsyncClient` is created lazily and reused for the lifetime of
    the provider instance; call :meth:`aclose` during shutdown/tests.
    """

    name: str = "base"
    supports_json: bool = True

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings: Settings = settings or get_settings()
        self._client = client
        self._owns_client = client is None

    # -- lifecycle / availability ------------------------------------------

    @property
    @abstractmethod
    def api_key(self) -> str | None:
        """The configured API key (never logged)."""

    def is_available(self) -> bool:
        """A key is required for every real provider."""
        return bool(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.settings.llm_timeout_s))
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the shared client if this provider owns it."""
        if self._client is not None and self._owns_client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    # -- request/response hooks --------------------------------------------

    @abstractmethod
    def _build_request(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        """Return ``(url, body, extra_headers)`` for the provider's endpoint."""

    @abstractmethod
    def _parse_response(self, body: dict[str, Any]) -> str:
        """Extract the assistant text from a successful response body."""

    def _extract_usage(self, body: dict[str, Any]) -> Usage:
        """Hook for providers with a non-OpenAI usage schema."""
        return _extract_openai_usage(body)

    def _response_model(self, body: dict[str, Any]) -> str | None:
        """Hook for providers that echo the served model in the body."""
        if isinstance(body, dict):
            model = body.get("model")
            if isinstance(model, str) and model:
                return model
        return None

    def _retry_after(self, response: httpx.Response, body: Any) -> float | None:
        header = _parse_retry_after(response.headers.get("Retry-After"))
        if header is not None:
            return header
        return _find_retry_delay(body)

    def _check_body_error(self, body: Any, status_code: int) -> None:
        """Hook for provider-specific errors carried in an otherwise HTTP-200 body."""
        return None

    def _raise_for_status(self, response: httpx.Response, body: Any, *, started: float) -> None:
        """Map an HTTP status to the typed error taxonomy (no provider retries here)."""
        status = response.status_code
        delay = self._retry_after(response, body)
        # Provider-specific signals in the body take precedence over the bare
        # status (OpenRouter, for example, can report 429 inside a 200/400 body).
        self._check_body_error(body, status)
        if 200 <= status < 300:
            return

        message = f"{self.name} HTTP {status}: {truncate_for_log(_body_error_text(body), 240)}"
        common: dict[str, Any] = {
            "provider": self.name,
            "status_code": status,
            "retry_after_s": delay,
            "details": {"body": body} if isinstance(body, dict) else None,
        }
        if status in (401, 403) or (status == 400 and _is_auth_failure(body)):
            raise ProviderAuthError(message, **common)
        if status == 429:
            raise ProviderRateLimitError(message, **common)
        if status == 402:
            # Out of credits: another provider may work, but retrying this one cannot.
            raise ProviderAuthError(f"{self.name} has no remaining credits (HTTP 402)", **common)
        if 500 <= status < 600:
            raise ProviderServerError(message, **common)
        raise ProviderResponseError(message, **common)

    async def _post_json(
        self,
        url: str,
        *,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """POST JSON and return ``(body, latency_ms)`` or raise a typed error."""
        started = time.perf_counter()
        try:
            response = await self._get_client().post(
                url, json=payload, headers=headers, params=params
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{self.name} request timed out after {self.settings.llm_timeout_s}s: {exc}",
                provider=self.name,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderServerError(
                f"{self.name} connection failed: {exc}", provider=self.name
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        try:
            body = response.json()
        except (ValueError, TypeError) as exc:
            # Still classify by status even when the body is not JSON (e.g. an
            # HTML error page from a proxy).
            self._raise_for_status(response, None, started=started)
            raise ProviderResponseError(
                f"{self.name} returned a non-JSON body (HTTP {response.status_code})",
                provider=self.name,
                status_code=response.status_code,
            ) from exc
        if not isinstance(body, dict):
            self._raise_for_status(response, body, started=started)
            raise ProviderResponseError(
                f"{self.name} returned a non-object JSON body",
                provider=self.name,
                status_code=response.status_code,
            )
        self._raise_for_status(response, body, started=started)
        return body, latency_ms

    # -- public completion -------------------------------------------------

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: str | None = None,
    ) -> LLMResponse:
        """Send a request through the shared client and normalize the response."""
        url, payload, extra_headers = self._build_request(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        headers = {"Accept": "application/json", **extra_headers}
        body, latency_ms = await self._post_json(url, payload=payload, headers=headers)
        try:
            text = self._parse_response(body)
        except ProviderError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                f"{self.name} response missing expected fields: {exc}",
                provider=self.name,
                status_code=200,
                details={"body": body},
            ) from exc
        return LLMResponse(
            text=text,
            model=str(self._response_model(body) or getattr(self, "model", self.name)),
            provider=self.name,
            usage=self._extract_usage(body),
            latency_ms=round(latency_ms, 3),
            raw=body,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r} available={self.is_available()}>"


def _extract_openai_usage(body: dict[str, Any]) -> Usage:
    """Read token counts from an OpenAI-compatible ``usage`` object.

    Recognizes ``prompt_tokens``/``completion_tokens`` and the
    ``input_tokens``/``output_tokens`` aliases used by some gateways.
    """
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return Usage()
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
    result = Usage(prompt_tokens=_coerce_int(prompt), completion_tokens=_coerce_int(completion))
    if result.total_tokens == 0 and "total_tokens" in usage:
        total = _coerce_int(usage["total_tokens"])
        result = Usage(prompt_tokens=0, completion_tokens=total)
    return result


__all__ = [
    "BaseHTTPProvider",
    "ChatProvider",
    "LLMResponse",
    "Message",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderServerError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "Usage",
    "truncate_for_log",
]
