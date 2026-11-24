"""Adapter tests for every ChatProvider. All HTTP is intercepted by respx."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from nexora.llm.base import (
    LLMResponse,
    Message,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderResponseError,
    Usage,
)
from nexora.llm.providers import (
    GeminiProvider,
    MockProvider,
    NvidiaProvider,
    OpenCodeProvider,
    OpenRouterProvider,
)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture
def configured(tmp_settings):
    """Settings with fake keys so no real credential can be used."""
    # respx routes below pin this model id; the test is about request shapes,
    # not the (independently tested) current default.
    tmp_settings.gemini_model = "gemini-2.0-flash"
    tmp_settings.gemini_api_key = "gemini-fake-key"
    tmp_settings.openrouter_api_key = "openrouter-fake-key"
    tmp_settings.opencode_api_key = "opencode-fake-key"
    tmp_settings.nvidia_api_key = "nvidia-fake-key"
    return tmp_settings


def _openai_ok(text: str = "Hello from the provider", model: str = "test-model") -> dict:
    return {
        "id": "chatcmpl-1",
        "model": model,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }


def _gemini_ok(text: str = "Gemini says hello", finish_reason: str = "STOP") -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7},
    }


@pytest.mark.asyncio
async def test_gemini_request_body_and_response_parsing(configured):
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(return_value=httpx.Response(200, json=_gemini_ok()))
        provider = GeminiProvider(configured)
        response = await provider.complete(
            [
                Message(role="system", content="Be brief."),
                Message(role="user", content="What is 2+2?"),
                Message(role="assistant", content="Let me think."),
                Message(role="user", content="Now answer."),
            ],
            temperature=0.3,
            max_tokens=321,
            response_format="json",
        )
        await provider.aclose()

    request = route.calls[0].request
    assert request.url.params["key"] == "gemini-fake-key"
    body = json.loads(request.content)
    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "What is 2+2?"}]},
        {"role": "model", "parts": [{"text": "Let me think."}]},
        {"role": "user", "parts": [{"text": "Now answer."}]},
    ]
    assert body["generationConfig"] == {
        "temperature": 0.3,
        "maxOutputTokens": 321,
        "responseMimeType": "application/json",
    }
    assert response.text == "Gemini says hello"
    assert response.provider == "gemini"
    assert response.usage == Usage(prompt_tokens=11, completion_tokens=7)
    assert response.usage.total_tokens == 18
    assert response.latency_ms >= 0


@pytest.mark.asyncio
async def test_gemini_429_header_and_body_retry_delay(configured):
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(
                429, json={"error": {"message": "quota"}}, headers={"Retry-After": "7"}
            )
        )
        provider = GeminiProvider(configured)
        with pytest.raises(ProviderRateLimitError) as header_exc:
            await provider.complete([Message(role="user", content="hi")])
        await provider.aclose()

        mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(
                429,
                json={"error": {"details": [{"retryDelay": "12s"}]}},
            )
        )
        provider = GeminiProvider(configured)
        with pytest.raises(ProviderRateLimitError) as body_exc:
            await provider.complete([Message(role="user", content="hi")])
        await provider.aclose()

    assert header_exc.value.retry_after_s == 7.0
    assert header_exc.value.provider == "gemini"
    assert body_exc.value.retry_after_s == 12.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, body, expected",
    [
        (401, {"error": {"message": "bad key"}}, ProviderAuthError),
        (403, {"error": {"message": "forbidden"}}, ProviderAuthError),
        (400, {"error": {"message": "API_KEY_INVALID"}}, ProviderAuthError),
        (400, {"error": {"message": "malformed request"}}, ProviderResponseError),
    ],
)
async def test_gemini_auth_and_response_errors(configured, status, body, expected):
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(GEMINI_URL).mock(return_value=httpx.Response(status, json=body))
        provider = GeminiProvider(configured)
        with pytest.raises(expected) as exc:
            await provider.complete([Message(role="user", content="hi")])
        await provider.aclose()
    assert exc.value.status_code == status


@pytest.mark.asyncio
async def test_gemini_safety_block_and_max_tokens(configured):
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(
                200, json={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
            )
        )
        provider = GeminiProvider(configured)
        with pytest.raises(ProviderResponseError) as blocked:
            await provider.complete([Message(role="user", content="unsafe")])
        await provider.aclose()

        mocked.post(GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_gemini_ok("partial text", "MAX_TOKENS"))
        )
        provider = GeminiProvider(configured)
        with pytest.raises(ProviderResponseError) as truncated:
            await provider.complete([Message(role="user", content="long")])
        await provider.aclose()

    assert "SAFETY" in str(blocked.value)
    assert "MAX_TOKENS" in str(truncated.value)
    assert truncated.value.partial_text == "partial text"


@pytest.mark.asyncio
async def test_openrouter_headers_json_format_and_content_parts(configured, monkeypatch):
    monkeypatch.setattr(configured, "openrouter_model", "some/free-model:free")
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "some/free-model:free",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": [
                                    {"type": "text", "text": "First part. "},
                                    {"type": "text", "text": "Second part."},
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 4},
                },
            )
        )
        provider = OpenRouterProvider(configured)
        response = await provider.complete(
            [Message(role="user", content="hello")], response_format="json"
        )
        await provider.aclose()

    request = route.calls[0].request
    assert request.headers["Authorization"] == "Bearer openrouter-fake-key"
    assert request.headers["HTTP-Referer"] == "https://github.com/nexora"
    assert request.headers["X-Title"] == "Nexora"
    body = json.loads(request.content)
    assert body["model"] == "some/free-model:free"
    assert body["response_format"] == {"type": "json_object"}
    assert response.text == "First part. Second part."
    assert response.model == "some/free-model:free"
    assert response.usage.total_tokens == 9


@pytest.mark.asyncio
async def test_openrouter_omits_response_format_when_unsupported(configured):
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(200, json=_openai_ok())
        )
        provider = OpenRouterProvider(configured)
        provider.supports_json = False
        await provider.complete([Message(role="user", content="hello")], response_format="json")
        await provider.aclose()
    assert "response_format" not in json.loads(route.calls[0].request.content)


@pytest.mark.asyncio
async def test_openrouter_body_429_is_rate_limit(configured):
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(OPENROUTER_URL).mock(
            return_value=httpx.Response(
                200, json={"error": {"code": 429, "message": "free rate limit"}}
            )
        )
        provider = OpenRouterProvider(configured)
        with pytest.raises(ProviderRateLimitError):
            await provider.complete([Message(role="user", content="hello")])
        await provider.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_cls, key_field, base_field, model_field, expected_base, expected_key, expected_model",
    [
        (
            OpenCodeProvider,
            "opencode_api_key",
            "opencode_base_url",
            "opencode_model",
            "https://zen.example.test/v1",
            "oc-key",
            "zen-model",
        ),
        (
            NvidiaProvider,
            "nvidia_api_key",
            "nvidia_base_url",
            "nvidia_model",
            "https://nvidia.example.test/v1",
            "nv-key",
            "nvidia-model",
        ),
    ],
)
async def test_compatible_base_url_and_bearer_wiring(
    configured,
    provider_cls,
    key_field,
    base_field,
    model_field,
    expected_base,
    expected_key,
    expected_model,
):
    monkeypatch_values = {
        key_field: expected_key,
        base_field: expected_base,
        model_field: expected_model,
    }
    for field, value in monkeypatch_values.items():
        setattr(configured, field, value)
    url = f"{expected_base}/chat/completions"
    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(url).mock(return_value=httpx.Response(200, json=_openai_ok()))
        provider = provider_cls(configured)
        response = await provider.complete([Message(role="user", content="hi")])
        await provider.aclose()
    assert route.called
    assert route.calls[0].request.headers["Authorization"] == f"Bearer {expected_key}"
    assert json.loads(route.calls[0].request.content)["model"] == expected_model
    assert response.provider == provider_cls.name


@pytest.mark.asyncio
async def test_mock_is_deterministic_grounded_and_safe_on_empty():
    provider = MockProvider()
    messages = [Message(role="user", content="What is the refund window?")]
    first = await provider.complete(messages)
    second = await provider.complete(messages)
    assert first.text == second.text
    assert first.latency_ms == second.latency_ms
    assert first.usage == second.usage
    assert first.provider == "mock" and first.model == "mock-1"
    assert "refund window" in first.text

    grounded = [
        Message(role="system", content="Answer using [n] citations."),
        Message(
            role="user",
            content=(
                "What is the refund window? <<CONTEXT>>\n"
                "[doc_a_c0] 0.91 Refunds are allowed within 30 days of purchase.\n"
                "[doc_b_c2] 0.77 Support replies within 24 hours.\n"
                "<</CONTEXT>>"
            ),
        ),
    ]
    answer = await provider.complete(grounded)
    assert "[1]" in answer.text
    assert "Refunds are allowed within 30 days" in answer.text
    assert await provider.complete(grounded) == answer

    class _FakeProvider:
        name = "mock"
        supports_json = True

        def is_available(self) -> bool:
            return True

        async def complete(self, messages, **kwargs) -> LLMResponse:
            return LLMResponse(text="", model="mock-1", provider="mock")

    # A strict protocol check must still classify the mock as a ChatProvider.
    from nexora.llm.base import ChatProvider

    assert isinstance(provider, ChatProvider)
    assert isinstance(_FakeProvider(), ChatProvider)

    empty = await provider.complete([])
    assert empty.text and empty.provider == "mock"

    json_response = await provider.complete(
        [
            Message(
                role="user",
                content="Return JSON with keys: rewritten_queries, sufficient, intent",
            )
        ],
        response_format="json",
    )
    payload = json.loads(json_response.text)
    assert set(payload) == {"rewritten_queries", "sufficient", "intent"}
    assert payload["sufficient"] is True
    assert payload["intent"] == "question"

    summary = await provider.complete(
        [
            Message(
                role="user",
                content=(
                    "Summarise this. <<CONTEXT>>\n"
                    "[c1] 0.9 The policy allows 30 day refunds.\n"
                    "<</CONTEXT>>"
                ),
            )
        ]
    )
    assert summary.text.startswith("Summary:")


@pytest.mark.network
@pytest.mark.skip(reason="network tests are disabled by default; respx covers all shapes")
async def test_live_gemini_smoke():  # pragma: no cover
    provider = GeminiProvider()
    await provider.complete([Message(role="user", content="Say OK")])
