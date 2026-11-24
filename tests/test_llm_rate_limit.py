"""Outbound per-provider token-bucket limits in the LLM router.

The fake clock and sleeper make wait-vs-fallthrough decisions deterministic;
``respx`` keeps every HTTP call offline.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from nexora.llm.base import Message
from nexora.llm.registry import LLMRouter, ProviderRegistry, ResponseCache

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture
def clock():
    now = [0.0]
    return now, lambda: now[0]


@pytest.fixture
def advancing_sleeper(clock):
    now, _ = clock
    calls: list[float] = []

    async def _sleep(seconds: float) -> None:
        calls.append(seconds)
        now[0] += seconds  # the fake clock advances exactly as much as we waited

    return calls, _sleep


@pytest.fixture
def no_sleep():
    calls: list[float] = []

    async def _sleep(seconds: float) -> None:
        calls.append(seconds)

    return calls, _sleep


@pytest.fixture
def rl_settings(tmp_settings):
    # GEMINI_URL in this module pins this model id; rate limiting is independent
    # of the default model (see tests/test_default_models.py).
    tmp_settings.gemini_model = "gemini-2.0-flash"
    tmp_settings.gemini_api_key = "gemini-fake"
    tmp_settings.openrouter_api_key = "openrouter-fake"
    tmp_settings.opencode_api_key = None
    tmp_settings.nvidia_api_key = None
    tmp_settings.llm_primary = "gemini"
    tmp_settings.llm_fallback = ["openrouter", "mock"]
    tmp_settings.llm_cache_enabled = False
    tmp_settings.llm_max_retries = 0
    tmp_settings.rate_limit_burst = 2
    tmp_settings.rate_limit_per_minute = 30  # refill 0.5/s -> 1 token in 2.0s
    return tmp_settings


def _gemini_ok(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 5},
    }


def _openrouter_ok(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def _messages(text: str) -> list[Message]:
    return [Message(role="user", content=text)]


@pytest.mark.asyncio
async def test_burst_then_short_wait_succeeds(rl_settings, clock, advancing_sleeper):
    """capacity=2, refill=0.5/s: two free calls, then one 2s wait and a third call."""

    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_gemini_ok("online"))
        )
        now, _clock = clock
        calls, sleeper = advancing_sleeper
        router = LLMRouter(ProviderRegistry(rl_settings), clock=_clock, sleep=sleeper)

        results = [await router.complete(_messages(f"question {index}")) for index in range(3)]

    assert [result.provider for result in results] == ["gemini"] * 3
    assert route.call_count == 3
    assert calls == [2.0]  # waited exactly the computed retry_after, once
    assert router.health()["gemini"]["tokens_available"] == pytest.approx(0.0)
    assert router.rate_limit_config["capacity"] == 2.0
    assert router.rate_limit_config["refill_per_sec"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_long_retry_after_falls_through_to_next_provider(rl_settings, clock, no_sleep):
    """capacity=1, refill=0.1/s: retry_after=10s > 2s -> cooldown + fallback."""

    rl_settings.rate_limit_burst = 1
    rl_settings.rate_limit_per_minute = 6
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_gemini_ok("first"))
        )
        secondary = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok("fallback worked"))
        )
        _, _clock = clock
        calls, sleeper = no_sleep
        router = LLMRouter(ProviderRegistry(rl_settings), clock=_clock, sleep=sleeper)

        first = await router.complete(_messages("one"))
        second = await router.complete(_messages("two"))

    assert first.provider == "gemini"
    assert second.provider == "openrouter"
    # Degradation is reserved for the last-resort mock; a real fallback that
    # answered successfully is a normal (non-degraded) response.
    assert second.degraded is False
    assert primary.call_count == 1
    assert secondary.call_count == 1
    assert calls == []  # no wait: the retry was too long
    assert router.health()["gemini"]["cooldown_remaining_s"] > 0


@pytest.mark.asyncio
async def test_mock_never_consumes_or_waits_for_tokens(rl_settings, clock, no_sleep):
    """A deliberate mock-only configuration is immune to outbound throttling."""

    rl_settings.llm_primary = "mock"
    rl_settings.llm_fallback = ["mock"]
    rl_settings.rate_limit_burst = 1
    rl_settings.rate_limit_per_minute = 0  # no refill at all
    _, _clock = clock
    calls, sleeper = no_sleep
    router = LLMRouter(ProviderRegistry(rl_settings), clock=_clock, sleep=sleeper)

    results = [await router.complete(_messages(f"offline {i}")) for i in range(5)]

    assert all(result.provider == "mock" for result in results)
    assert all(result.degraded is False for result in results)
    assert calls == []
    assert router.health()["mock"]["tokens_available"] == pytest.approx(1.0)
    assert router.health()["mock"]["cooldown_remaining_s"] == 0.0


@pytest.mark.asyncio
async def test_cache_hit_never_consumes_a_token(rl_settings, clock, no_sleep):
    """The response cache is checked before any bucket or HTTP call."""

    rl_settings.rate_limit_burst = 1
    rl_settings.rate_limit_per_minute = 0
    rl_settings.llm_cache_enabled = True
    _, _clock = clock
    calls, sleeper = no_sleep
    router = LLMRouter(
        ProviderRegistry(rl_settings),
        clock=_clock,
        sleep=sleeper,
        cache=ResponseCache(True, clock=_clock),
    )

    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_gemini_ok("cached"))
        )
        first = await router.complete(_messages("same question"))
        cached = await router.complete(_messages("same question"))
        assert first.cached is False
        assert cached.cached is True
        assert route.call_count == 1
        assert router.health()["gemini"]["tokens_available"] == pytest.approx(0.0)

        # A different prompt has no cache hit and the spent bucket cannot
        # refill, so the router falls through to mock without a new HTTP call.
        miss = await router.complete(_messages("a different question"))

    assert miss.provider == "mock"
    assert route.call_count == 1
    assert router.health()["gemini"]["tokens_available"] == pytest.approx(0.0)
    assert calls == []


@pytest.mark.asyncio
async def test_fallback_order_preserved_when_primary_is_throttled(rl_settings, clock, no_sleep):
    """gemini -> openrouter -> mock ordering is unchanged by local throttling."""

    rl_settings.rate_limit_burst = 1
    rl_settings.rate_limit_per_minute = 0
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_gemini_ok("primary"))
        )
        secondary = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok("secondary"))
        )
        _, _clock = clock
        calls, sleeper = no_sleep
        router = LLMRouter(ProviderRegistry(rl_settings), clock=_clock, sleep=sleeper)

        first = await router.complete(_messages("first"))
        second = await router.complete(_messages("second"))

    assert first.provider == "gemini"
    assert second.provider == "openrouter"
    assert primary.call_count == 1
    assert secondary.call_count == 1
    assert router.health()["gemini"]["tokens_available"] == pytest.approx(0.0)
    assert router.health()["openrouter"]["tokens_available"] == pytest.approx(0.0)
