"""Internal screening markers must never reach a user-visible answer.

A marker copied out of the rendered context is not a verifiable claim. The
graph repairs once with an explicit instruction, then abstains with the exact
shared reason if the second answer is still marked.
"""

from __future__ import annotations

import asyncio
from typing import Any

from nexora.graph.nodes import GraphNodes
from nexora.graph.prompts import build_repair_prompt
from nexora.graph.workflow import NexoraGraph
from nexora.llm.base import LLMResponse, Usage
from nexora.models import QueryRequest, RetrievedChunk
from nexora.observability.tracing import TraceStore
from nexora.retrieval.hybrid import RetrievalResult
from nexora.validation.citations import ABSTENTION_MESSAGE, validate_answer
from nexora.validation.injection import SCREENING_MARKER_REASON
from nexora.validation.policy import AbstentionInputs, should_abstain

CHUNK_TEXT = "Refund policy: refunds are allowed within 30 days of purchase."
QUOTE = "refunds are allowed within 30 days of purchase"
CLEAN_ANSWER = f'Refunds are allowed within 30 days of purchase [1] "{QUOTE}".'
MARKED_ANSWER = "[redacted: instruction_override] and [redacted: exfiltration] " + CLEAN_ANSWER


def passage() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="doc-1::c0000",
        doc_id="doc-1",
        text=CHUNK_TEXT,
        score=0.0327,
        filename="policy.md",
        section="Refunds",
    )


class FakeRetriever:
    def __init__(self) -> None:
        chunk = passage()
        self.result = RetrievalResult(
            chunks=[chunk], dense_candidates=[chunk], sparse_candidates=[]
        )

    def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
        return self.result


class ScriptedRouter:
    """Returns one scripted answer per ``complete`` call and records prompts."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.messages: list[list[Any]] = []

    async def complete(self, messages: list[Any], **kwargs: Any) -> LLMResponse:
        self.messages.append(messages)
        index = len(self.messages) - 1
        return LLMResponse(
            text=self.answers[index] if index < len(self.answers) else self.answers[-1],
            model="scripted",
            provider="scripted",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
            latency_ms=1.0,
        )

    async def complete_json(self, messages: list[Any], **kwargs: Any) -> dict[str, Any]:
        return {"rewritten_queries": [], "scores": [], "sufficient": True}


def make_graph(settings: Any, repo: Any, router: ScriptedRouter) -> NexoraGraph:
    settings.llm_primary = "mock"
    settings.llm_fallback = ["mock"]
    settings.llm_cache_enabled = False
    nodes = GraphNodes(
        FakeRetriever(),
        router,
        repo,
        settings,
        TraceStore(settings),
    )
    return NexoraGraph(nodes, settings, trace_store=TraceStore(settings), repo=repo)


def prompt_text(messages: list[Any]) -> str:
    return "\n".join(str(getattr(message, "content", message)) for message in messages)


def test_validate_answer_flags_marker_as_not_grounded() -> None:
    _, result = validate_answer(MARKED_ANSWER, [passage()])
    assert result.passed is False
    assert SCREENING_MARKER_REASON in result.reasons
    assert result.quote_match_ratio == 1.0  # grounding alone must not rescue it


def test_policy_flags_marker_flag() -> None:
    abstain, reasons = should_abstain(
        AbstentionInputs(retrieved=[object()], answer_has_screening_marker=True)
    )
    assert abstain is True
    assert SCREENING_MARKER_REASON in reasons


def test_marked_answer_triggers_one_repair_and_clean_repair_is_accepted(tmp_settings, repo) -> None:
    router = ScriptedRouter([MARKED_ANSWER, CLEAN_ANSWER])
    graph = make_graph(tmp_settings, repo, router)
    response = asyncio.run(graph.answer(QueryRequest(query="What is the refund window?")))

    assert len(router.messages) == 2  # generation + exactly one repair
    repair_prompt = prompt_text(router.messages[1])
    assert "Do not quote, repeat or paraphrase any [redacted: ...] marker" in repair_prompt
    assert "Answer only from the surrounding unredacted text" in repair_prompt
    assert response.abstained is False, response.validation.reasons
    assert response.answer == CLEAN_ANSWER
    assert "[redacted:" not in response.answer
    assert SCREENING_MARKER_REASON not in response.validation.reasons


def test_still_marked_after_repair_abstains_with_exact_reason(tmp_settings, repo) -> None:
    router = ScriptedRouter([MARKED_ANSWER, MARKED_ANSWER])
    graph = make_graph(tmp_settings, repo, router)
    response = asyncio.run(graph.answer(QueryRequest(query="What is the refund window?")))

    assert len(router.messages) == 2  # no second repair attempt
    assert response.abstained is True
    assert response.answer == ABSTENTION_MESSAGE
    assert response.citations == [] and response.confidence == 0.0
    assert SCREENING_MARKER_REASON in response.validation.reasons
    assert "[redacted:" not in response.answer


def test_word_redacted_without_marker_is_untouched(tmp_settings, repo) -> None:
    answer = (
        'The redacted version is available [1] "refunds are allowed within 30 days of purchase".'
    )
    router = ScriptedRouter([answer])
    graph = make_graph(tmp_settings, repo, router)
    response = asyncio.run(graph.answer(QueryRequest(query="What is the refund window?")))

    assert len(router.messages) == 1  # no repair path
    assert response.abstained is False, response.validation.reasons
    assert response.answer == answer
    assert "redacted" in response.answer  # ordinary prose, not a screening marker


def test_no_marker_reaches_final_answer_on_any_path(tmp_settings, repo) -> None:
    for answers in ([MARKED_ANSWER, CLEAN_ANSWER], [MARKED_ANSWER, MARKED_ANSWER], [CLEAN_ANSWER]):
        router = ScriptedRouter(answers)
        graph = make_graph(tmp_settings, repo, router)
        response = asyncio.run(graph.answer(QueryRequest(query="What is the refund window?")))
        assert "[redacted:" not in response.answer
        assert all("[redacted:" not in reason for reason in response.validation.reasons)


def test_repair_prompt_has_no_marker_rule_for_clean_answers() -> None:
    prompt = prompt_text(build_repair_prompt("q", "[1] ctx", "clean draft", ["bad quote"]))
    assert "Do not quote, repeat or paraphrase any [redacted: ...] marker" not in prompt
