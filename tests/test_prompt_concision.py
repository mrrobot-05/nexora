"""Answer-prompt concision rules and the deterministic context contract."""

from __future__ import annotations

import asyncio

from nexora.core.ids import new_trace_id
from nexora.graph.nodes import GraphNodes
from nexora.graph.prompts import (
    CONTEXT_CLOSE,
    CONTEXT_OPEN,
    SYSTEM_ANSWER,
    build_answer_prompt,
    render_context,
)
from nexora.llm.registry import LLMRouter, ProviderRegistry
from nexora.models import QueryRequest, RetrievedChunk
from nexora.retrieval.hybrid import RetrievalResult

CONSTRAINTS = (
    "at most three sentences",
    "short bulleted list",
    "State each fact once",
    "Do not restate the question",
    "single best passage per claim",
    "at most 12 words",
    "immediately after the marker",
    "otherwise paraphrase",
    "Do not echo passage headers, filenames or section names",
)


def test_system_prompt_states_every_concision_rule() -> None:
    for phrase in CONSTRAINTS:
        assert phrase in SYSTEM_ANSWER, phrase


def test_system_prompt_states_question_alignment_and_list_precedence() -> None:
    # q030: a genuine quote can still answer the wrong question.
    assert "actually answers the question" in SYSTEM_ANSWER
    assert "adjacent topic" in SYSTEM_ANSWER
    assert "rule 9's list exception is the only" in SYSTEM_ANSWER.lower()
    # The offline provider's abstention sentinel must stay out of the prompt.
    assert "abstain" not in SYSTEM_ANSWER.lower()


def test_context_markers_remain_intact_in_answer_prompt() -> None:
    messages = build_answer_prompt("What is the refund window?", '[1] "Refunds take 30 days."')
    assert messages[0].content == SYSTEM_ANSWER
    user = messages[1].content
    assert f"{CONTEXT_OPEN}\n[1]" in user
    assert f"\n{CONTEXT_CLOSE}" in user
    assert "Question: What is the refund window?" in user


def test_mock_provider_still_answers_from_rendered_context(tmp_settings, repo) -> None:
    tmp_settings.llm_primary = "mock"
    tmp_settings.llm_fallback = ["mock"]
    tmp_settings.llm_cache_enabled = False
    passage = RetrievedChunk(
        chunk_id="doc-1::c0000",
        doc_id="doc-1",
        text="Refund policy: customers may request a full refund within 30 days of purchase.",
        score=0.0327,
        filename="refunds.md",
        section="Refunds",
    )
    context, kept = render_context([passage])
    assert kept == [passage]

    class Retriever:
        def retrieve(self, query: str, **kwargs: object) -> RetrievalResult:
            return RetrievalResult(chunks=[passage])

    nodes = GraphNodes(
        Retriever(),
        LLMRouter(ProviderRegistry(tmp_settings)),
        repo,
        tmp_settings,
    )
    state = {
        "request": QueryRequest(query="What is the refund window?"),
        "query": "What is the refund window?",
        "doc_ids": None,
        "trace_id": new_trace_id(),
        "retrieved": kept,
        "context": context,
        "retrieval_loops": 1,
        "repair_loops": 0,
        "metrics": {},
    }
    out = asyncio.run(nodes.generate(state))
    assert "[1]" in out["draft_answer"]
    assert "30 days of purchase" in out["draft_answer"]
    assert out["provider"] == "mock"
