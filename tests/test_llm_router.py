"""Router tests: fallback, retries, cooldowns, cache, health and structured output."""

from __future__ import annotations

import httpx
import pytest
import respx

from nexora.llm.base import (
    LLMResponse,
    Message,
    ProviderResponseError,
    Usage,
)
from nexora.llm.providers import MockProvider
from nexora.llm.registry import (
    PROVIDER_CLASSES,
    LLMRouter,
    ProviderRegistry,
    ResponseCache,
)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture
def configured(tmp_settings):
    # GEMINI_URL in this module pins this model id; router behaviour is
    # independent of the default model (see tests/test_default_models.py).
    tmp_settings.gemini_model = "gemini-2.0-flash"
    tmp_settings.gemini_api_key = "gemini-fake"
    tmp_settings.openrouter_api_key = "openrouter-fake"
    tmp_settings.opencode_api_key = None
    tmp_settings.nvidia_api_key = None
    tmp_settings.llm_primary = "gemini"
    tmp_settings.llm_fallback = ["openrouter", "mock"]
    tmp_settings.llm_cache_enabled = False
    tmp_settings.llm_max_retries = 0
    return tmp_settings


@pytest.fixture
def sleeper():
    calls: list[float] = []

    async def _sleep(seconds: float) -> None:
        calls.append(seconds)

    return calls, _sleep


def _gemini_ok(text: str = "Gemini answer") -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 5},
    }


def _openrouter_ok(text: str = "OpenRouter answer") -> dict:
    return {
        "model": "free-model",
        "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6},
    }


def _router(configured, sleeper, **kwargs):
    return LLMRouter(ProviderRegistry(configured), sleep=sleeper[1], **kwargs)


@pytest.mark.asyncio
async def test_fallback_from_429_to_secondary(configured, sleeper):
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(
                429, json={"error": {"message": "quota"}}, headers={"Retry-After": "9"}
            )
        )
        secondary = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok())
        )
        router = _router(configured, sleeper)
        result = await router.complete([Message(role="user", content="Question?")])

    assert result.provider == "openrouter"
    assert result.text == "OpenRouter answer"
    assert primary.call_count == 1
    assert secondary.call_count == 1
    health = router.health()
    assert health["gemini"]["cooldown_remaining_s"] > 0
    assert health["gemini"]["failures"] == 1
    assert health["openrouter"]["successes"] == 1
    assert router.last_error is None
    assert router.stats()["degraded"] == 0


@pytest.mark.asyncio
async def test_auth_error_marks_unhealthy_and_never_retries(configured, sleeper):
    configured.llm_max_retries = 3
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "invalid key"}})
        )
        mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok("Fallback worked"))
        )
        router = _router(configured, sleeper)
        result = await router.complete([Message(role="user", content="Question?")])

    assert result.text == "Fallback worked"
    assert primary.call_count == 1
    assert sleeper[0] == []
    assert router.health()["gemini"]["healthy"] is False
    assert router.health()["gemini"]["available"] is True

    # A second call skips the unhealthy provider entirely.
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "invalid key"}})
        )
        mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok("Again"))
        )
        result = await router.complete([Message(role="user", content="Other question?")])
    assert primary.call_count == 0
    assert result.text == "Again"


@pytest.mark.asyncio
async def test_all_providers_fail_returns_degraded_mock(configured, sleeper):
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(GEMINI_URL).mock(return_value=httpx.Response(503, text="down"))
        mocked.post(OPENROUTER_URL).mock(return_value=httpx.Response(500, json={"error": "down"}))
        router = _router(configured, sleeper)
        result = await router.complete([Message(role="user", content="Question?")])

    assert result.provider == "mock"
    assert result.raw["degraded"] is True
    assert result.raw["reason"] == "all providers failed"
    assert router.last_error is not None
    assert router.stats()["degraded"] == 1
    assert router.health()["mock"]["healthy"] is True


@pytest.mark.asyncio
async def test_local_token_bucket_throttle_marks_mock_degraded(configured, sleeper):
    """A mock answer caused by the router's own bucket is rate_limited_local."""
    configured.openrouter_api_key = None
    configured.rate_limit_per_minute = 1  # 1/60 token per second: huge retry_after
    configured.rate_limit_burst = 1
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=_gemini_ok()))
        router = _router(configured, sleeper)
        first = await router.complete([Message(role="user", content="first")])
        assert first.provider == "gemini" and first.degraded is False
        second = await router.complete([Message(role="user", content="second")])

    assert primary.call_count == 1  # second call never reached HTTP
    assert second.provider == "mock"
    assert second.degraded is True
    assert second.raw["degraded"] is True
    assert second.raw["reason"] == "rate_limited_local"
    assert router.stats()["degraded"] == 1


@pytest.mark.asyncio
async def test_retries_respect_max_retries_with_instant_sleeper(configured, sleeper):
    configured.llm_max_retries = 2
    with respx.mock(assert_all_called=False) as mocked:
        primary = mocked.post(GEMINI_URL).mock(
            side_effect=[
                httpx.Response(500, json={"error": "server"}),
                httpx.Response(503, text="unavailable"),
                httpx.Response(200, json=_gemini_ok("Recovered")),
            ]
        )
        router = _router(configured, sleeper)
        result = await router.complete([Message(role="user", content="Question?")])

    assert result.text == "Recovered"
    assert primary.call_count == 3
    assert len(sleeper[0]) == 2
    assert router.stats()["retries"] == 2


@pytest.mark.asyncio
async def test_cache_hit_skips_http_and_is_clearable(configured, sleeper):
    configured.llm_cache_enabled = True
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=_gemini_ok()))
        router = LLMRouter(
            ProviderRegistry(configured),
            sleep=sleeper[1],
            cache=ResponseCache(True),
        )
        messages = [Message(role="user", content="Cache me")]
        first = await router.complete(messages)
        second = await router.complete(messages)
        assert first.cached is False
        assert second.cached is True
        assert second.text == first.text
        assert route.call_count == 1
        assert router.stats()["cache_hits"] == 1

        router.clear_cache()
        third = await router.complete(messages)
        assert third.cached is False
        assert route.call_count == 2


@pytest.mark.asyncio
async def test_disabled_cache_never_stores(configured, sleeper):
    configured.llm_cache_enabled = True
    cache = ResponseCache(False)
    router = LLMRouter(ProviderRegistry(configured), sleep=sleeper[1], cache=cache)
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=_gemini_ok()))
        await router.complete([Message(role="user", content="one")])
        await router.complete([Message(role="user", content="one")])
        assert route.call_count == 2
    assert len(cache) == 0


@pytest.mark.asyncio
async def test_complete_json_parses_fenced_output_and_repairs_once(
    configured, sleeper, monkeypatch
):
    class FakeJSONProvider(MockProvider):
        def __init__(self, settings):
            super().__init__(settings)
            self.calls = 0

        async def complete(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                text = '```json\n{"rewritten_queries": ["a"], "sufficient": true}\n```'
            elif self.calls == 2:
                text = "{not valid json"
            else:
                text = '```json\n{"rewritten_queries": ["fixed"], "sufficient": false}\n```'
            return LLMResponse(
                text=text,
                model=self.model,
                provider=self.name,
                usage=Usage(),
                raw={"calls": self.calls},
            )

    monkeypatch.setitem(PROVIDER_CLASSES, "mock", FakeJSONProvider)
    configured.llm_primary = "mock"
    configured.llm_fallback = []
    router = _router(configured, sleeper)

    first = await router.complete_json([Message(role="user", content="Give JSON")])
    assert first == {"rewritten_queries": ["a"], "sufficient": True}

    second = await router.complete_json([Message(role="user", content="Give JSON again")])
    assert second == {"rewritten_queries": ["fixed"], "sufficient": False}
    assert router.registry.build("mock").calls == 3  # 1st: one call; 2nd: invalid + repair


@pytest.mark.asyncio
async def test_complete_json_raises_after_failed_repair(configured, sleeper, monkeypatch):
    class BrokenJSONProvider(MockProvider):
        async def complete(self, messages, **kwargs):
            return LLMResponse(
                text="still not json", model=self.model, provider=self.name, usage=Usage()
            )

    monkeypatch.setitem(PROVIDER_CLASSES, "mock", BrokenJSONProvider)
    configured.llm_primary = "mock"
    configured.llm_fallback = []
    router = _router(configured, sleeper)
    with pytest.raises(ProviderResponseError):
        await router.complete_json([Message(role="user", content="Give JSON")])


@pytest.mark.asyncio
async def test_mock_json_works_through_router(configured, sleeper):
    configured.llm_primary = "mock"
    configured.llm_fallback = []
    router = _router(configured, sleeper)
    data = await router.complete_json(
        [Message(role="user", content="Return JSON with keys: sufficient, intent")]
    )
    assert data == {"sufficient": True, "intent": "question"}


def test_registry_available_and_chain(configured):
    registry = ProviderRegistry(configured)
    assert registry.available() == ["gemini", "openrouter", "mock"]
    assert [p.name for p in registry.chain()] == ["gemini", "openrouter", "mock"]

    empty = ProviderRegistry(configured)
    for field in ("gemini_api_key", "openrouter_api_key", "opencode_api_key", "nvidia_api_key"):
        setattr(empty.settings, field, None)
    assert empty.available() == ["mock"]
    assert [p.name for p in empty.chain()] == ["mock"]


@pytest.mark.asyncio
async def test_prefer_moves_provider_to_front(configured, sleeper):
    with respx.mock(assert_all_called=False) as mocked:
        or_route = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openrouter_ok("Preferred"))
        )
        router = _router(configured, sleeper)
        result = await router.complete(
            [Message(role="user", content="Question?")], prefer="openrouter"
        )
    assert result.text == "Preferred"
    assert or_route.call_count == 1
