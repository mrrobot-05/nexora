"""Provider registry, fallback router, response cache and health tracking.

Public entry points for the rest of the application::

    registry = ProviderRegistry(settings)
    router = LLMRouter(registry)
    answer = await router.complete(messages, temperature=0.1, max_tokens=1024)
    data = await router.complete_json(messages)

The router never lets an LLM outage become an application error: after every
provider in the chain fails, a deterministic :class:`MockProvider` response is
returned with ``LLMResponse.degraded = True`` (mirrored in ``raw["degraded"]``)
and a WARNING is logged.  The graph treats such an answer as a signal to abstain.
A deliberate mock-only configuration (offline/demo/test) is *not* degraded: the
flag is derived from the providers actually attempted in this call, not from the
settings.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from nexora.config import Settings, get_settings
from nexora.core.errors import ProviderUnavailableError
from nexora.core.logging import get_logger
from nexora.core.security import TokenBucket
from nexora.llm.base import (
    ChatProvider,
    LLMResponse,
    Message,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
    truncate_for_log,
)
from nexora.llm.providers import (
    GeminiProvider,
    MockProvider,
    NvidiaProvider,
    OpenCodeProvider,
    OpenRouterProvider,
)

logger = get_logger(__name__)

#: Default provider implementations. Tests (and deployments) may replace an
#: entry; :func:`register` takes precedence over this mapping.
PROVIDER_CLASSES: dict[str, type[ChatProvider]] = {
    "gemini": GeminiProvider,
    "openrouter": OpenRouterProvider,
    "opencode": OpenCodeProvider,
    "nvidia": NvidiaProvider,
    "mock": MockProvider,
}

_FACTORIES: dict[str, Callable[[Settings], ChatProvider]] = {}


def register(name: str, factory: Callable[[Settings], ChatProvider]) -> None:
    """Register (or replace) the factory used to build ``name`` from Settings.

    Custom registrations win over :data:`PROVIDER_CLASSES` and are process-wide,
    mirroring the contract in docs/ARCHITECTURE.md §4.
    """
    _FACTORIES[name] = factory


def get_provider(name: str, settings: Settings | None = None) -> ChatProvider:
    """Build a single provider (convenience wrapper around :class:`ProviderRegistry`)."""
    return ProviderRegistry(settings).build(name)


# ---------------------------------------------------------------------------
# Response cache (in-memory LRU + TTL)
# ---------------------------------------------------------------------------


class ResponseCache:
    """Bounded LRU cache with a 15-minute TTL. Thread-safe enough for one loop."""

    MAX_ENTRIES = 256
    TTL_S = 15 * 60

    def __init__(self, enabled: bool = True, *, clock: Callable[[], float] | None = None) -> None:
        self.enabled = enabled
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, tuple[float, LLMResponse]] = OrderedDict()

    def get(self, key: str) -> LLMResponse | None:
        if not self.enabled:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if expires_at <= self._clock():
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return response

    def set(self, key: str, response: LLMResponse) -> None:
        if not self.enabled:
            return
        self._entries[key] = (self._clock() + self.TTL_S, response)
        self._entries.move_to_end(key)
        while len(self._entries) > self.MAX_ENTRIES:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ProviderRegistry:
    """Builds provider instances lazily and caches them by name."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings: Settings = settings or get_settings()
        self._providers: dict[str, ChatProvider] = {}

    def build(self, name: str) -> ChatProvider:
        """Return a cached provider instance, or raise :class:`ProviderUnavailableError`."""
        existing = self._providers.get(name)
        if existing is not None:
            return existing
        factory = _FACTORIES.get(name) or PROVIDER_CLASSES.get(name)
        if factory is None:
            raise ProviderUnavailableError(
                f"Provider {name!r} is not registered", details={"provider": name}
            )
        # Built-in providers require a configured key; custom registered factories
        # decide for themselves via ``is_available()`` below.
        if name not in _FACTORIES and not self.settings.provider_availability().get(name, False):
            raise ProviderUnavailableError(
                f"Provider {name!r} has no configured API key", details={"provider": name}
            )
        try:
            provider = factory(self.settings)  # type: ignore[call-arg]
        except TypeError:
            # Allow simple zero-argument factories registered by tests/plugins.
            provider = factory()  # type: ignore[call-arg]
        if not provider.is_available():
            raise ProviderUnavailableError(
                f"Provider {name!r} is not available", details={"provider": name}
            )
        self._providers[name] = provider
        return provider

    def available(self) -> list[str]:
        """Provider names in configured priority order, usable ones only.

        The order is ``[llm_primary] + llm_fallback`` with duplicates removed and
        ``mock`` forced to the end as the universal safety net.
        """
        configured = [self.settings.llm_primary, *self.settings.llm_fallback]
        ordered: list[str] = []
        for name in configured:
            if name not in ordered and name != "mock":
                ordered.append(name)
        ordered.append("mock")

        result: list[str] = []
        for name in ordered:
            try:
                provider = self.build(name)
            except ProviderUnavailableError:
                continue
            if provider.is_available():
                result.append(name)
        # ``mock`` is exempt from key checks; build() above never rejects it.
        if "mock" not in result:  # pragma: no cover - defensive
            result.append("mock")
        return result

    def chain(self) -> list[ChatProvider]:
        """Instantiate the available providers in fallback order."""
        return [self.build(name) for name in self.available()]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _default_sleep(seconds: float) -> None:
    """Real sleeper used outside tests (bounded by the caller)."""
    await asyncio.sleep(seconds)


def _message_payload(messages: list[Message]) -> list[dict[str, str]]:
    return [
        m.model_dump() if hasattr(m, "model_dump") else {"role": m.role, "content": m.content}
        for m in messages
    ]


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, re.I | re.S)
    if match:
        stripped = match.group(1).strip()
    return stripped


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating a single markdown code fence."""
    parsed = json.loads(_strip_json_fences(text))
    if not isinstance(parsed, dict):
        raise ValueError("response was valid JSON but not an object")
    return parsed


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class LLMRouter:
    """Fallback router with retries, per-provider cooldowns, cache and health stats."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        cache: ResponseCache | None = None,
        clock: Callable[[], float] | None = None,
        concurrency: int = 4,
    ) -> None:
        self.registry = registry
        self.settings: Settings = registry.settings
        self._sleep = sleep or _default_sleep
        self._clock = clock or time.monotonic
        # Explicit ``cache`` may be an empty/disabled cache: never use truthiness.
        self._cache = (
            cache
            if cache is not None
            else ResponseCache(self.settings.llm_cache_enabled, clock=self._clock)
        )
        self._concurrency = max(1, int(concurrency))
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        # Outbound per-provider token buckets, independent of the inbound API
        # limiter.  Capacity/refill come from the same Settings and the buckets
        # share the router's injected clock so tests stay deterministic.
        capacity = max(1.0, float(self.settings.rate_limit_burst))
        refill_per_sec = max(0.0, float(self.settings.rate_limit_per_minute) / 60.0)
        self.rate_limit_config = {
            "capacity": capacity,
            "burst": float(self.settings.rate_limit_burst),
            "per_minute": float(self.settings.rate_limit_per_minute),
            "refill_per_sec": refill_per_sec,
        }
        self._buckets: dict[str, TokenBucket] = {
            name: TokenBucket(capacity, refill_per_sec, clock=self._clock)
            for name in PROVIDER_CLASSES
        }
        self._cooldowns: dict[str, float] = {}
        self._unhealthy: set[str] = set()
        self._failures: dict[str, int] = {}
        self._successes: dict[str, int] = {}
        self._stats: dict[str, int] = {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "retries": 0,
            "fallbacks": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "degraded": 0,
        }
        self.last_error: ProviderError | None = None

    # -- internals ---------------------------------------------------------

    def _ordered_names(self, prefer: str | list[str] | None) -> list[str]:
        preferred: list[str] = []
        if isinstance(prefer, str):
            preferred = [prefer]
        elif prefer:
            preferred = list(prefer)
        return list(dict.fromkeys([*preferred, *self.registry.available()]))

    def _semaphore(self, name: str) -> asyncio.Semaphore:
        sem = self._semaphores.get(name)
        if sem is None:
            sem = asyncio.Semaphore(self._concurrency)
            self._semaphores[name] = sem
        return sem

    def _cache_key(
        self,
        provider: ChatProvider,
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        response_format: str | None,
    ) -> str:
        model_hint = f"{provider.name}:{getattr(provider, 'model', '')}"
        material = json.dumps(
            {
                "model_hint": model_hint,
                "messages": _message_payload(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _record_failure(self, name: str, exc: ProviderError) -> None:
        self._failures[name] = self._failures.get(name, 0) + 1
        self._stats["failures"] += 1
        self.last_error = exc
        logger.warning(
            "LLM provider %s failed: %s",
            name,
            truncate_for_log(str(exc), 240),
            extra={"provider": name, "error_code": exc.code},
        )

    def _backoff(self, attempt: int) -> float:
        # Capped so that tests using the real sleeper remain fast.
        return min(0.25 * (2**attempt), 1.0) + random.uniform(0.0, 0.1)

    def _bucket(self, name: str) -> TokenBucket:
        """Return (lazily creating for custom providers) the bucket for *name*."""

        bucket = self._buckets.get(name)
        if bucket is None:
            bucket = TokenBucket(
                self.rate_limit_config["capacity"],
                self.rate_limit_config["refill_per_sec"],
                clock=self._clock,
            )
            self._buckets[name] = bucket
        return bucket

    async def _acquire_slot(
        self,
        name: str,
        *,
        sleeper: Callable[[float], Awaitable[None]],
        deadline_s: float | None,
        started: float,
    ) -> bool:
        """Consume one outbound token for *name*, or report a local throttle.

        The deterministic ``mock`` never consumes a token.  When the bucket is
        empty we wait once for ``retry_after`` seconds, but only when the wait
        is short (<= 2s) and fits inside the deadline; otherwise a brief
        cooldown is recorded and the caller falls through to the next provider.
        """

        if name == "mock":
            return True
        bucket = self._bucket(name)
        if bucket.try_acquire():
            return True
        retry_after = bucket.retry_after_s
        within_deadline = deadline_s is None or (self._clock() - started + retry_after < deadline_s)
        if retry_after <= 2.0 and within_deadline:
            self._stats["retries"] += 1
            await sleeper(retry_after)
            if bucket.try_acquire():
                return True
        # Local throttle: keep this provider out of the chain briefly and let
        # the remaining providers answer.  Cap the cooldown so recovery is fast.
        self._cooldowns[name] = self._clock() + min(max(retry_after, 0.05), 5.0)
        logger.warning(
            "LLM provider %s locally rate limited; falling through (retry_after=%.3fs)",
            name,
            retry_after,
            extra={"provider": name},
        )
        return False

    # -- public API --------------------------------------------------------

    def clear_cache(self) -> None:
        """Drop all cached LLM responses."""
        self._cache.clear()

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: str | None = None,
        prefer: str | list[str] | None = None,
        deadline_s: float | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        """Complete a chat via the fallback chain.

        ``prefer`` moves one provider (or a list) to the front of the chain.
        ``deadline_s`` caps total wall time; ``sleep`` overrides the injected
        retry sleeper for this call.  A failure always yields a degraded mock
        response rather than raising.
        """
        self._stats["requests"] += 1
        sleeper = sleep or self._sleep
        started = self._clock()
        names = self._ordered_names(prefer)

        # Cache lookup happens before any HTTP call, across the whole chain.
        for name in names:
            try:
                provider = self.registry.build(name)
            except ProviderUnavailableError:
                continue
            key = self._cache_key(provider, messages, temperature, max_tokens, response_format)
            cached = self._cache.get(key)
            if cached is not None:
                self._stats["cache_hits"] += 1
                hit = cached.model_copy(deep=True)
                hit.cached = True
                if hit.provider == "mock" and str(names[0]).casefold() != "mock":
                    # A mock response cached by a mock-only call must not be
                    # presented as a real-provider answer in a later chain.
                    hit.degraded = True
                    raw = dict(hit.raw) if isinstance(hit.raw, dict) else {}
                    raw.setdefault("degraded", True)
                    raw.setdefault("reason", "all providers failed")
                    hit.raw = raw
                logger.debug("LLM cache hit for provider %s", name, extra={"provider": name})
                return hit
        self._stats["cache_misses"] += 1

        attempted_any = False
        # Degradation is a property of *this* call's chain. Any real provider
        # that was requested but could not produce a result makes a mock answer
        # degraded: either it failed upstream (``provider_failed``) or the
        # router's own token bucket skipped it (``local_throttled``). A global
        # failure counter would mislabel later mock-only calls.
        provider_failed = False
        local_throttled = False
        real_requested = str(names[0]).casefold() != "mock"

        def _failed(name: str, exc: ProviderError) -> None:
            nonlocal provider_failed
            self._record_failure(name, exc)
            if name != "mock":
                provider_failed = True

        def _mark_degraded(response: LLMResponse) -> None:
            """Label a mock result as not-a-real-provider result, with a reason."""
            reason = (
                "rate_limited_local"
                if local_throttled and not provider_failed
                else "all providers failed"
            )
            response.degraded = True
            response.raw = {
                "degraded": True,
                "reason": reason,
                "last_error": (
                    str(self.last_error)
                    if provider_failed and self.last_error is not None
                    else None
                ),
            }
            self._stats["degraded"] += 1
            logger.warning("LLM answer came from mock after %s", reason)

        for name in names:
            if deadline_s is not None and self._clock() - started >= deadline_s:
                break
            if name in self._unhealthy:
                continue
            remaining_cooldown = self._cooldowns.get(name, 0.0) - self._clock()
            if remaining_cooldown > 0:
                continue
            try:
                provider = self.registry.build(name)
            except ProviderUnavailableError as exc:
                self.last_error = exc  # type: ignore[assignment]
                continue

            attempted_any = True
            max_attempts = max(1, int(self.settings.llm_max_retries) + 1)
            key = self._cache_key(provider, messages, temperature, max_tokens, response_format)
            for attempt in range(max_attempts):
                if deadline_s is not None and self._clock() - started >= deadline_s:
                    break
                if not await self._acquire_slot(
                    name, sleeper=sleeper, deadline_s=deadline_s, started=started
                ):
                    # The router's own bucket skipped this provider. It is not
                    # an upstream outage, but a mock answer here is still not a
                    # real-provider answer and must be marked as such.
                    local_throttled = True
                    break
                try:
                    async with self._semaphore(name):
                        response = await provider.complete(
                            messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_format=response_format,
                        )
                except ProviderRateLimitError as exc:
                    _failed(name, exc)
                    self._cooldowns[name] = self._clock() + (
                        exc.retry_after_s if exc.retry_after_s is not None else 60.0
                    )
                    break  # immediately try the next provider
                except ProviderAuthError as exc:
                    _failed(name, exc)
                    self._unhealthy.add(name)  # process-wide, never retried
                    break
                except ProviderResponseError as exc:
                    _failed(name, exc)
                    break  # malformed output: retrying unchanged input cannot help
                except (ProviderServerError, ProviderTimeoutError) as exc:
                    _failed(name, exc)
                    if attempt + 1 < max_attempts and (
                        deadline_s is None or self._clock() - started < deadline_s
                    ):
                        self._stats["retries"] += 1
                        await sleeper(self._backoff(attempt))
                        continue
                    break
                except Exception as exc:  # defensive: a broken adapter must not 500 the app
                    wrapped = ProviderResponseError(
                        f"{name} raised an unexpected {type(exc).__name__}: {exc}",
                        provider=name,
                    )
                    _failed(name, wrapped)
                    break
                else:
                    response.provider = provider.name
                    if not response.model:
                        response.model = str(getattr(provider, "model", provider.name))
                    if provider.name == "mock" and real_requested:
                        # A real provider was requested but could not answer.
                        # The mock result is never evidence, whether the cause
                        # was an upstream failure or local throttling.
                        _mark_degraded(response)
                    degraded = response.degraded or (
                        isinstance(response.raw, dict) and response.raw.get("degraded") is True
                    )
                    response.degraded = bool(degraded)
                    self._successes[name] = self._successes.get(name, 0) + 1
                    self._stats["successes"] += 1
                    if not degraded:
                        self.last_error = None
                        self._cache.set(key, response)
                    if attempted_any and name != names[0]:
                        self._stats["fallbacks"] += 1
                    return response

        # Last resort: deterministic mock. Flag it whenever a real provider was
        # requested and did not answer (upstream failure or local throttle).
        # A mock-only chain is a normal offline answer and stays non-degraded.
        mock = self.registry.build("mock")
        response = await mock.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        if real_requested:
            _mark_degraded(response)
        return response

    async def complete_json(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        prefer: str | list[str] | None = None,
        deadline_s: float | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Ask for a single JSON object and parse it, with one repair attempt.

        Raises :class:`ProviderResponseError` only if both the original and the
        repaired responses are unparseable.  Works with the deterministic mock,
        which returns valid JSON in JSON mode.
        """
        json_messages = [
            *messages,
            Message(
                role="system",
                content="Respond with a single valid JSON object and no surrounding prose.",
            ),
        ]
        kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "prefer": prefer,
            "deadline_s": deadline_s,
            "sleep": sleep,
        }
        first = await self.complete(json_messages, response_format="json", **kwargs)
        try:
            return _parse_json_object(first.text)
        except (ValueError, TypeError) as exc:
            parse_error = str(exc)

        # Exactly one repair attempt, with the parse error appended.
        repair_messages = [
            *json_messages,
            Message(
                role="user",
                content=(
                    f"Your previous response was not valid JSON ({truncate_for_log(parse_error, 160)}). "
                    "Return only a valid JSON object, with no markdown or explanation."
                ),
            ),
            Message(role="assistant", content=truncate_for_log(first.text, 400)),
        ]
        repair = await self.complete(repair_messages, response_format="json", **kwargs)
        try:
            return _parse_json_object(repair.text)
        except (ValueError, TypeError) as exc:
            raise ProviderResponseError(
                f"LLM returned invalid JSON after one repair attempt: {exc}",
                provider=getattr(repair, "provider", "unknown"),
                details={"original": truncate_for_log(first.text, 400)},
            ) from exc

    # -- observability -----------------------------------------------------

    def health(self) -> dict[str, dict[str, Any]]:
        """Per-provider availability, health, cooldown and counters."""
        availability = self.settings.provider_availability()
        names = list(
            dict.fromkeys(
                [
                    *self._ordered_names(None),
                    *self._cooldowns,
                    *self._failures,
                    *self._successes,
                    *self._unhealthy,
                ]
            )
        )
        result: dict[str, dict[str, Any]] = {}
        for name in names:
            remaining = max(0.0, self._cooldowns.get(name, 0.0) - self._clock())
            available = bool(availability.get(name, False)) or name == "mock"
            result[name] = {
                "available": available,
                "healthy": available and name not in self._unhealthy and remaining <= 0,
                "cooldown_remaining_s": round(remaining, 3),
                "failures": self._failures.get(name, 0),
                "successes": self._successes.get(name, 0),
                "tokens_available": round(self._bucket(name).available, 3),
            }
        return result

    def stats(self) -> dict[str, Any]:
        """Snapshot of router counters (safe to serialize)."""
        return {
            **dict(self._stats),
            "cache_entries": len(self._cache),
            "by_provider": {
                name: {
                    "failures": info["failures"],
                    "successes": info["successes"],
                }
                for name, info in self.health().items()
            },
        }


__all__ = [
    "LLMRouter",
    "PROVIDER_CLASSES",
    "ProviderRegistry",
    "ResponseCache",
    "get_provider",
    "register",
]
