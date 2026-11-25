"""Provider-outage degradation must abstain, never answer from the mock.

Covers the router's per-call degraded flag (as opposed to a global failure
counter) and the full graph path that turns a degraded answer into an abstention.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from nexora.graph.nodes import GraphNodes
from nexora.graph.workflow import NexoraGraph
from nexora.llm.base import LLMResponse, Message, Usage
from nexora.llm.registry import LLMRouter, ProviderRegistry
from nexora.models import QueryRequest, RetrievedChunk
from nexora.retrieval.hybrid import RetrievalResult
from nexora.validation.citations import ABSTENTION_MESSAGE

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
)
STRONG_TEXT = "Refund policy: refunds are allowed within 30 days of purchase."


@pytest.fixture
def outage_settings(tmp_settings):
    # GEMINI_URL in this module pins this model id; degradation behaviour is
    # independent of the default model (see tests/test_default_models.py).
    tmp_settings.gemini_model = "gemini-2.0-flash"
    tmp_settings.gemini_api_key = "gemini-fake"
    tmp_settings.llm_primary = "gemini"
    tmp_settings.llm_fallback = ["mock"]
    tmp_settings.llm_cache_enabled = False
    tmp_settings.llm_max_retries = 0
    return tmp_settings


@pytest.fixture
def instant_sleeper():
    async def _sleep(seconds: float) -> None:
        return None

    return _sleep


# --- router ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_failing_primary_then_mock_is_degraded(outage_settings, instant_sleeper):
    """(a) A real provider failed in this call -> the mock answer is degraded."""

    with respx.mock(assert_all_called=False) as mocked:
        route = mocked.post(GEMINI_URL).mock(return_value=httpx.Response(503, text="down"))
        router = LLMRouter(ProviderRegistry(outage_settings), sleep=instant_sleeper)
        result = await router.complete([Message(role="user", content="Question?")])

    assert route.call_count == 1
    assert result.provider == "mock"
    assert result.degraded is True
    assert result.raw["degraded"] is True
    assert result.raw["reason"] == "all providers failed"
    assert router.stats()["degraded"] == 1


@pytest.mark.asyncio
async def test_mock_primary_only_is_not_degraded(outage_settings, instant_sleeper):
    """(b) Every attempted provider was mock -> a normal, non-degraded answer."""

    outage_settings.llm_primary = "mock"
    outage_settings.llm_fallback = ["mock"]
    router = LLMRouter(ProviderRegistry(outage_settings), sleep=instant_sleeper)
    result = await router.complete([Message(role="user", content="Question?")])

    assert result.provider == "mock"
    assert result.degraded is False
    assert result.raw.get("degraded") is not True
    assert router.stats()["degraded"] == 0


@pytest.mark.asyncio
async def test_degraded_flag_is_per_call_not_leaked_by_earlier_outage(
    outage_settings, instant_sleeper
):
    """A later mock-only call must not inherit an earlier call's degradation."""

    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(GEMINI_URL).mock(return_value=httpx.Response(503, text="down"))
        router = LLMRouter(ProviderRegistry(outage_settings), sleep=instant_sleeper)
        first = await router.complete([Message(role="user", content="outage")])
        assert first.degraded is True

    outage_settings.llm_primary = "mock"
    outage_settings.llm_fallback = ["mock"]
    second = await router.complete([Message(role="user", content="offline demo")])
    assert second.degraded is False


# --- full graph ------------------------------------------------------------


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="doc1::c0000",
        doc_id="doc1",
        text=STRONG_TEXT,
        score=2.0 / 61.0,  # top of the theoretical RRF range -> sufficient evidence
        filename="policy.md",
        page=1,
        section="Refunds",
    )


class _Retriever:
    def retrieve(self, query, **kwargs) -> RetrievalResult:
        return RetrievalResult(chunks=[_chunk()], dense_candidates=[_chunk()], sparse_candidates=[])


class _FakeRouter:
    def __init__(self, response: LLMResponse) -> None:
        self.response = response
        self.calls = 0

    async def complete(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        return self.response.model_copy(deep=True)

    async def complete_json(self, messages, **kwargs) -> dict:
        return {"scores": [], "sufficient": True, "reasons": []}


def _graph(tmp_settings, repo, response: LLMResponse) -> tuple[NexoraGraph, _FakeRouter]:
    router = _FakeRouter(response)
    nodes = GraphNodes(_Retriever(), router, repo, tmp_settings)
    return NexoraGraph(nodes, tmp_settings, repo=repo), router


def _response(*, degraded: bool) -> LLMResponse:
    return LLMResponse(
        text=f'[1] "{STRONG_TEXT}"',
        model="mock-1",
        provider="mock",
        usage=Usage(prompt_tokens=10, completion_tokens=8),
        latency_ms=1.0,
        degraded=degraded,
    )


@pytest.mark.asyncio
async def test_degraded_graph_answer_abstains_with_zero_confidence(tmp_settings, repo):
    """(c) Degraded fake router -> abstained, degraded, no citations, confidence 0."""

    graph, router = _graph(tmp_settings, repo, _response(degraded=True))
    response = await graph.answer(QueryRequest(query="What is the refund window?"))

    assert router.calls == 1
    assert response.abstained is True
    assert response.degraded is True
    assert response.citations == []
    assert response.confidence == 0.0
    assert response.answer == ABSTENTION_MESSAGE
    assert any("degraded" in reason.lower() for reason in response.validation.reasons)

    # Machine-readable proof for the review record.
    print(
        json.dumps(
            {
                "abstained": response.abstained,
                "degraded": response.degraded,
                "confidence": response.confidence,
                "citations": len(response.citations),
                "reasons": response.validation.reasons,
            }
        )
    )


@pytest.mark.asyncio
async def test_normal_mock_graph_answer_is_not_degraded(tmp_settings, repo):
    """(d) The same graph with a normal mock answer produces a grounded response."""

    graph, router = _graph(tmp_settings, repo, _response(degraded=False))
    response = await graph.answer(QueryRequest(query="What is the refund window?"))

    assert router.calls == 1
    assert response.abstained is False
    assert response.degraded is False
    assert response.citations
    assert response.confidence > 0.0
    assert response.answer != ABSTENTION_MESSAGE

    print(
        json.dumps(
            {
                "abstained": response.abstained,
                "degraded": response.degraded,
                "confidence": response.confidence,
                "citations": len(response.citations),
            }
        )
    )
