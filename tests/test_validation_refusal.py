"""Refusals emitted as answer text are normalised to terminal abstention."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from nexora.graph.nodes import GraphNodes
from nexora.graph.workflow import NexoraGraph
from nexora.llm.base import Message
from nexora.llm.providers import MockProvider
from nexora.models import QueryRequest, RetrievedChunk
from nexora.observability.tracing import TraceStore
from nexora.retrieval.hybrid import RetrievalResult
from nexora.validation.citations import ABSTENTION_MESSAGE, validate_answer
from nexora.validation.policy import AbstentionInputs, should_abstain
from nexora.validation.refusal import is_refusal

# Exact answer text from q042 in the postfix report: a refusal with a real
# citation attached, so citation/quote validation alone passes it as an answer.
Q042_ANSWER = (
    "I don't have enough reliable evidence in the provided documents to answer that. "
    '[1] "Compensation for on-call shifts is not covered in this runbook."'
)
RUNBOOK_CHUNK = "Compensation for on-call shifts is not covered in this runbook."


@pytest.mark.parametrize(
    "answer",
    [
        Q042_ANSWER,
        ABSTENTION_MESSAGE,
        "The provided context does not contain the answer.",
        "There is no information in the provided documents.",
        "It cannot be determined from the provided context.",
        "That is not specified in the provided documents.",
        "I don't know.",
        "I am unable to answer.",
    ],
)
def test_whole_answer_refusals_detected(answer: str) -> None:
    assert is_refusal(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Refunds are available within 30 calendar days of purchase [1].",
        # A refusal phrase inside an otherwise substantive answer is not a refusal.
        "The refund policy does not contain an exception, so refunds take 30 days [1].",
        "I don't know the exact date, but the handbook says 2022-06-01 [1].",
        "Based on the provided documents, the refund window is 30 days [1].",
    ],
)
def test_substantive_answers_with_refusal_phrases_are_not_refusals(answer: str) -> None:
    assert is_refusal(answer) is False


def test_validate_answer_rejects_cited_refusal() -> None:
    passages = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            text=RUNBOOK_CHUNK,
            score=0.9,
            filename="security-runbook.md",
        )
    ]
    citations, result = validate_answer(Q042_ANSWER, passages)
    assert [citation.chunk_id for citation in citations] == ["c1"]
    assert result.quote_match_ratio == 1.0  # the quote is genuine
    assert result.passed is False
    assert any("refusal" in reason for reason in result.reasons)


def test_policy_flags_refusal_draft() -> None:
    abstain, reasons = should_abstain(
        AbstentionInputs(retrieved=[object()], draft_answer=Q042_ANSWER)
    )
    assert abstain is True
    assert any("refusal" in reason for reason in reasons)


class RefusalMockProvider(MockProvider):
    """MockProvider scripted to emit the measured q042 refusal as its answer."""

    def _generate(
        self,
        messages: Any,
        *,
        response_format: str | None,
    ) -> str:
        if response_format == "json":
            return super()._generate(messages, response_format=response_format)
        return Q042_ANSWER


class MockRouterAdapter:
    """Exposes complete/complete_json from a MockProvider for GraphNodes."""

    def __init__(self, provider: MockProvider) -> None:
        self.provider = provider

    async def complete(self, messages: list[Message], **kwargs: Any) -> Any:
        return await self.provider.complete(messages, **kwargs)

    async def complete_json(self, messages: list[Message], **kwargs: Any) -> dict[str, Any]:
        return {"rewritten_queries": [], "scores": [], "sufficient": True}


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.result = RetrievalResult(chunks=chunks, dense_candidates=chunks, sparse_candidates=[])

    def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
        return self.result


def test_mock_provider_end_to_end_refusal_abstains(tmp_settings, repo) -> None:
    passage = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        text=RUNBOOK_CHUNK,
        score=0.0327,
        filename="security-runbook.md",
        section="Coverage limits",
    )
    tmp_settings.llm_primary = "mock"
    tmp_settings.llm_fallback = ["mock"]
    tmp_settings.llm_cache_enabled = False
    nodes = GraphNodes(
        FakeRetriever([passage]),
        MockRouterAdapter(RefusalMockProvider(tmp_settings)),
        repo,
        tmp_settings,
        TraceStore(tmp_settings),
    )
    graph = NexoraGraph(nodes, tmp_settings, trace_store=TraceStore(tmp_settings), repo=repo)
    response = asyncio.run(
        graph.answer(QueryRequest(query="What is the overtime rate on the weekend on-call shift?"))
    )
    assert response.abstained is True
    assert response.answer == ABSTENTION_MESSAGE
    assert response.citations == []
    assert response.confidence == 0.0
    assert any("refusal" in reason for reason in response.validation.reasons)
