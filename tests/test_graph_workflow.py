"""Compiled-graph topology and every routing branch, with fake nodes."""

from __future__ import annotations

import asyncio

import pytest

from nexora.graph.workflow import NODE_NAMES, build_workflow
from nexora.models import AnswerPayload, QueryRequest, ValidationResult

TRACE = "tr_workflow"


def payload(
    answer: str, *, abstained: bool, citations=None, confidence: float = 0.5
) -> AnswerPayload:
    return AnswerPayload(
        answer=answer,
        citations=citations or [],
        confidence=confidence,
        abstained=abstained,
        validation=ValidationResult(passed=not abstained),
        trace_id=TRACE,
    )


class FakeNodes:
    """Scripted nodes: each returns a partial state; flags live in ``metrics``."""

    def __init__(self, *, script: dict[str, list[dict]] | None = None) -> None:
        self.script = script or {}
        self.visits: list[str] = []

    def _visit(self, name: str) -> dict:
        self.visits.append(name)
        steps = self.script.get(name, [])
        return dict(steps.pop(0)) if steps else {}

    async def parse_query(self, state):
        return self._visit("parse_query")

    async def retrieve(self, state):
        return self._visit("retrieve")

    async def screen_passages(self, state):
        return self._visit("screen_passages")

    async def grade(self, state):
        return self._visit("grade")

    async def rewrite(self, state):
        return self._visit("rewrite")

    async def build_context(self, state):
        return self._visit("build_context")

    async def generate(self, state):
        return self._visit("generate")

    async def validate_citations(self, state):
        return self._visit("validate_citations")

    async def repair(self, state):
        return self._visit("repair")

    async def abstain(self, state):
        return self._visit("abstain")

    async def finalize(self, state):
        return self._visit("finalize")


def run(nodes: FakeNodes, settings) -> dict:
    graph = build_workflow(nodes, settings)
    return asyncio.run(
        graph.ainvoke(
            {
                "request": QueryRequest(query="a question"),
                "query": "a question",
                "trace_id": TRACE,
                "metrics": {},
                "retrieval_loops": 0,
                "repair_loops": 0,
            },
            config={"recursion_limit": 40},
        )
    )


@pytest.fixture
def workflow(tmp_settings, repo):
    nodes = FakeNodes()
    return build_workflow(nodes, tmp_settings), nodes


def test_topology_contains_both_loops(workflow):
    graph, _ = workflow
    compiled = graph.get_graph()
    assert set(NODE_NAMES).issubset(set(compiled.nodes))
    edges = {(edge.source, edge.target) for edge in compiled.edges}
    assert ("__start__", "parse_query") in edges
    assert ("parse_query", "retrieve") in edges
    assert ("retrieve", "screen_passages") in edges
    assert ("screen_passages", "grade") in edges
    # The retrieval loop: grade -> rewrite -> retrieve (retrieve is reachable twice).
    assert ("grade", "rewrite") in edges
    assert ("rewrite", "retrieve") in edges
    assert ("grade", "build_context") in edges
    assert ("grade", "abstain") in edges
    # The citation repair loop: validate -> repair -> validate.
    assert ("validate_citations", "repair") in edges
    assert ("repair", "validate_citations") in edges
    assert ("validate_citations", "finalize") in edges
    assert ("validate_citations", "abstain") in edges
    assert ("abstain", "__end__") in edges
    assert ("finalize", "__end__") in edges


def _grade(sufficient: bool, rewrite: bool = False) -> dict:
    return {
        "relevance_scores": {"c1": 0.8 if sufficient else 0.1},
        "metrics": {"evidence_sufficient": sufficient, "should_rewrite": rewrite},
        "should_rewrite": rewrite,
    }


def test_branch_sufficient_first_try(tmp_settings):
    final = payload("grounded answer", abstained=False)
    nodes = FakeNodes(
        script={
            "grade": [_grade(True)],
            "validate_citations": [
                {"validation": ValidationResult(passed=True), "should_repair": False}
            ],
            "finalize": [{"answer_payload": final}],
        }
    )
    state = run(nodes, tmp_settings)
    assert nodes.visits == [
        "parse_query",
        "retrieve",
        "screen_passages",
        "grade",
        "build_context",
        "generate",
        "validate_citations",
        "finalize",
    ]
    assert state["answer_payload"].trace_id == TRACE
    assert state["answer_payload"].abstained is False


def test_branch_rewrite_then_sufficient(tmp_settings):
    final = payload("answer after rewrite", abstained=False)
    nodes = FakeNodes(
        script={
            "grade": [_grade(False, rewrite=True), _grade(True)],
            "validate_citations": [{"validation": ValidationResult(passed=True)}],
            "finalize": [{"answer_payload": final}],
        }
    )
    state = run(nodes, tmp_settings)
    assert nodes.visits.count("retrieve") == 2
    assert "rewrite" in nodes.visits
    assert state["answer_payload"].abstained is False


def test_branch_no_evidence_abstains(tmp_settings):
    nodes = FakeNodes(
        script={
            "grade": [_grade(False)],
            "abstain": [{"answer_payload": payload("no evidence", abstained=True)}],
        }
    )
    state = run(nodes, tmp_settings)
    assert "rewrite" not in nodes.visits
    assert "generate" not in nodes.visits
    assert state["answer_payload"].abstained is True
    assert state["answer_payload"].trace_id == TRACE


def test_branch_injection_abstains(tmp_settings):
    nodes = FakeNodes(
        script={
            "grade": [_grade(True)],
            "validate_citations": [
                {
                    "validation": ValidationResult(
                        passed=False,
                        injection_detected=True,
                        reasons=["prompt injection detected in untrusted document text"],
                    ),
                    "should_repair": False,
                }
            ],
            "abstain": [
                {
                    "answer_payload": AnswerPayload(
                        answer="injected",
                        abstained=True,
                        confidence=0.0,
                        citations=[],
                        validation=ValidationResult(
                            passed=False,
                            injection_detected=True,
                            reasons=["prompt injection detected in untrusted document text"],
                        ),
                        trace_id=TRACE,
                    )
                }
            ],
        }
    )
    state = run(nodes, tmp_settings)
    assert "repair" not in nodes.visits
    assert state["answer_payload"].abstained is True
    assert state["answer_payload"].validation.injection_detected is True


def test_branch_repair_then_pass(tmp_settings):
    final = payload("repaired answer", abstained=False)
    nodes = FakeNodes(
        script={
            "grade": [_grade(True)],
            "validate_citations": [
                {
                    "validation": ValidationResult(passed=False, reasons=["bad quote"]),
                    "should_repair": True,
                },
                {"validation": ValidationResult(passed=True), "should_repair": False},
            ],
            "finalize": [{"answer_payload": final}],
        }
    )
    state = run(nodes, tmp_settings)
    assert nodes.visits.count("validate_citations") == 2
    assert nodes.visits.count("repair") == 1
    assert state["answer_payload"].abstained is False


def test_branch_repair_fails_then_abstains(tmp_settings):
    nodes = FakeNodes(
        script={
            "grade": [_grade(True)],
            "validate_citations": [
                {
                    "validation": ValidationResult(passed=False, reasons=["bad quote"]),
                    "should_repair": True,
                },
                {
                    "validation": ValidationResult(passed=False, reasons=["still bad"]),
                    "should_repair": False,
                },
            ],
            "abstain": [{"answer_payload": payload("unrepaired", abstained=True)}],
        }
    )
    state = run(nodes, tmp_settings)
    assert nodes.visits.count("repair") == 1
    assert state["answer_payload"].abstained is True
    assert state["answer_payload"].trace_id == TRACE
