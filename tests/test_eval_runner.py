"""Tests for the async evaluation runner (fake graph/repo) plus one slow integration.

The fake graph exercises the runner contract without any network: canned
``QueryResponse`` objects, per-case exceptions, trace lookups and concurrency.
The final test builds the real graph with the offline hash embedder and mock
provider over a temp corpus; it is marked ``slow``.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from nexora.config import Settings
from nexora.evaluation import metrics
from nexora.evaluation.dataset import GoldenCase, load_dataset
from nexora.evaluation.runner import (
    ANSWER_SOURCE_PATHS,
    EvalReport,
    EvaluationRunner,
    _retrieved_from_trace,
    answer_source_fingerprint,
)
from nexora.models import Citation, QueryResponse, ValidationResult

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"


def _case(index: int = 1) -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": f"q{index:03d}",
            "query": f"question {index}",
            "relevant_chunk_ids": ["b", "d"],
            "relevant_doc_filenames": ["faq.txt"],
            "expected_answer": "Refunds are available within 30 days.",
            "must_cite_doc_ids": ["doc1"],
            "must_cite_filenames": ["faq.txt"],
            "expected_abstain": False,
            "answerable": True,
            "difficulty": "easy",
            "tags": ["billing"],
            "anchor": "30 days",
            "notes": "test",
        }
    )


def _response(
    index: int, *, answer: str | None = None, citations: list[Citation] | None = None
) -> QueryResponse:
    return QueryResponse(
        answer=answer or "Refunds are available within 30 days.",
        citations=citations
        or [Citation(index=1, chunk_id="b", doc_id="doc1", filename="faq.txt", quote="30 days")],
        confidence=0.8,
        abstained=False,
        validation=ValidationResult(passed=True, quote_match_ratio=1.0),
        trace_id=f"tr_{index}",
    )


class FakeRepo:
    """Minimal repository: trace lookup and a single eval-run sink."""

    def __init__(self, traces: dict[str, Any] | None = None) -> None:
        self.traces = traces or {}
        self.saved: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        if trace_id not in self.traces:
            raise KeyError(trace_id)
        return self.traces[trace_id]

    def save_eval_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.saved.append((args, kwargs))
        return {"run_id": args[0]}


class FakeGraph:
    """Canned responses keyed by query, with optional failures and delay."""

    def __init__(
        self,
        responses: dict[str, QueryResponse],
        *,
        fails: set[str] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.responses = responses
        self.fails = fails or set()
        self.delay = delay
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0

    async def answer(self, request: Any) -> QueryResponse:
        self.calls.append(request.query)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if request.query in self.fails:
                raise RuntimeError("boom")
            return self.responses[request.query]
        finally:
            self.active -= 1


def _settings(tmp_path: Path, primary: str = "mock") -> Settings:
    return Settings(data_dir=tmp_path / "data", llm_primary=primary, llm_fallback=["mock"])


def _traces(trace_id: str, provider: str | None) -> dict[str, Any]:
    """One trace carrying the responder name and a minimal ranking."""
    return {
        trace_id: {
            "provider": provider,
            "graph_trace": {"retrieved_chunk_ids": ["b"]},
        }
    }


def _degraded_response(index: int) -> QueryResponse:
    return QueryResponse(
        answer="I don't have enough reliable evidence in the provided documents to answer that.",
        citations=[],
        confidence=0.0,
        abstained=True,
        validation=ValidationResult(
            passed=False, reasons=["all LLM providers failed; degraded fallback used"]
        ),
        trace_id=f"tr_degraded_{index}",
        degraded=True,
    )


class ReplayGraph:
    """Returns canned responses in order per query; records call counts."""

    def __init__(
        self,
        replies: dict[str, list[QueryResponse]],
        trace_ids: dict[str, list[str]] | None = None,
    ) -> None:
        self.replies = replies
        self.trace_ids = trace_ids or {}
        self.counts: Counter[str] = Counter()

    async def answer(self, request: Any) -> QueryResponse:
        index = self.counts[request.query]
        self.counts[request.query] += 1
        replies = self.replies[request.query]
        response = replies[min(index, len(replies) - 1)].model_copy(deep=True)
        ids = self.trace_ids.get(request.query)
        if ids:
            response.trace_id = ids[min(index, len(ids) - 1)]
        return response


@pytest.mark.asyncio
async def test_runner_aggregates_persists_once_and_writes_report(tmp_path: Path) -> None:
    cases = [_case(i) for i in range(1, 4)]
    graph = FakeGraph({case.query: _response(i) for i, case in enumerate(cases, 1)})
    repo = FakeRepo()  # no retrieved ids in traces: honest None retrieval metrics
    runner = EvaluationRunner(
        graph,
        repo,
        _settings(tmp_path),
        dataset_path=GOLDEN,
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run(cases, name="smoke")
    assert isinstance(report, EvalReport)
    assert report.cases == 3 and report.name == "smoke"
    assert report.dataset == str(GOLDEN)
    assert len(report.per_item) == 3
    assert report.metrics["recall@k"] is None and report.metrics["n_recall@k"] == 0
    assert report.metrics["answer_similarity"] == 1.0
    assert report.metrics["n_answer_similarity"] == 3
    assert report.metrics["answered"] == 3 and report.metrics["errors"] == 0
    assert len(repo.saved) == 1
    args, kwargs = repo.saved[0]
    assert args[0] == report.run_id and args[1] == "smoke"
    assert kwargs["duration_ms"] == report.duration_ms
    assert "gemini_api_key" in report.config  # redacted settings snapshot
    path = runner.last_report_path
    assert path is not None and path.is_file()
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["run_id"] == report.run_id and written["cases"] == 3
    assert written["metrics"]["answer_similarity"] == 1.0


@pytest.mark.asyncio
async def test_runner_case_error_does_not_abort_run(tmp_path: Path) -> None:
    cases = [_case(i) for i in range(1, 4)]
    graph = FakeGraph(
        {case.query: _response(i) for i, case in enumerate(cases, 1)},
        fails={cases[1].query},
    )
    runner = EvaluationRunner(
        graph, FakeRepo(), _settings(tmp_path), reports_dir=tmp_path / "reports"
    )
    report = await runner.run(cases)
    assert report.cases == 3
    assert report.metrics["errors"] == 1 and report.metrics["answered"] == 2
    assert report.per_item[1]["error"] == "RuntimeError: boom"
    assert report.per_item[1]["pass"] is False
    assert report.per_item[0]["pass"] is True and report.per_item[2]["pass"] is True
    assert graph.calls == [case.query for case in cases]


@pytest.mark.asyncio
async def test_runner_concurrency_two_keeps_input_order(tmp_path: Path) -> None:
    cases = [_case(i) for i in range(1, 5)]
    graph = FakeGraph({case.query: _response(i) for i, case in enumerate(cases, 1)}, delay=0.01)
    runner = EvaluationRunner(
        graph, FakeRepo(), _settings(tmp_path), concurrency=2, reports_dir=tmp_path / "reports"
    )
    report = await runner.run(cases)
    assert graph.max_active == 2
    assert [row["id"] for row in report.per_item] == [case.id for case in cases]


@pytest.mark.asyncio
async def test_runner_reads_retrieved_ids_from_trace(tmp_path: Path) -> None:
    case = _case()
    response = _response(1)
    traces = {
        response.trace_id: {
            "trace_id": response.trace_id,
            "graph_trace": {
                "retrieved": [
                    {"chunk_id": "a", "doc_id": "doc0"},
                    {"chunk_id": "b", "doc_id": "doc1"},
                ]
            },
        }
    }
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(traces),
        _settings(tmp_path),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.metrics["recall@k"] == 0.5
    assert report.metrics["mrr"] == 0.5
    assert report.metrics["n_recall@k"] == 1
    assert report.per_item[0]["retrieved_chunk_ids"] == ["a", "b"]


@pytest.mark.asyncio
async def test_runner_persist_false_and_progress_callback(tmp_path: Path) -> None:
    cases = [_case(i) for i in range(1, 3)]
    graph = FakeGraph({case.query: _response(i) for i, case in enumerate(cases, 1)})
    repo = FakeRepo()
    seen: list[int] = []
    runner = EvaluationRunner(graph, repo, _settings(tmp_path), reports_dir=tmp_path / "reports")
    report = await runner.run(cases, persist=False, on_progress=lambda *a: seen.append(a[0]))
    assert repo.saved == []
    assert seen == [1, 2]
    assert report.cases == 2


@pytest.mark.asyncio
async def test_runner_run_from_file_filters_dataset(tmp_path: Path) -> None:
    real_cases = load_dataset(GOLDEN)
    responses = {
        case.query: _response(i, answer=case.expected_answer)
        for i, case in enumerate(real_cases[:3], 1)
    }
    runner = EvaluationRunner(
        FakeGraph(responses),
        FakeRepo(),
        _settings(tmp_path),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run_from_file(GOLDEN, limit=3, ids=["q001", "q002"])
    assert report.cases == 2
    assert [row["id"] for row in report.per_item] == ["q001", "q002"]
    assert runner.dataset_path == Path(GOLDEN)


def test_answer_source_fingerprint_tracks_only_answer_sources(tmp_path: Path) -> None:
    source_root = tmp_path / "src"
    for relative in ANSWER_SOURCE_PATHS:
        target = source_root / relative
        if relative.endswith(".py"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("CONFIG = 1\n", encoding="utf-8")
        else:
            target.mkdir(parents=True, exist_ok=True)
    prompts = source_root / "nexora" / "graph" / "prompts.py"
    prompts.write_text("SYSTEM_ANSWER = 'v1'\n", encoding="utf-8")
    before = answer_source_fingerprint(source_root)

    prompts.write_text("SYSTEM_ANSWER = 'v2'\n", encoding="utf-8")
    after_prompt_change = answer_source_fingerprint(source_root)
    assert after_prompt_change != before

    script = tmp_path / "scripts" / "run_eval.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("FLAG = 1\n", encoding="utf-8")
    script.write_text("FLAG = 2\n", encoding="utf-8")
    assert answer_source_fingerprint(source_root) == after_prompt_change


def test_retrieved_from_trace_extractors() -> None:
    assert _retrieved_from_trace({"graph_trace": {"retrieved_chunk_ids": ["x", "y"]}}) == ["x", "y"]
    assert _retrieved_from_trace({"metrics": {"retrieved": [{"chunk_id": "z"}]}}) == ["z"]
    assert _retrieved_from_trace({"spans": [{"attributes": {"chunk_ids": ["p", "q"]}}]}) == [
        "p",
        "q",
    ]
    # retrieved_count alone is NOT a ranking: never invent ids from it.
    assert _retrieved_from_trace({"graph_trace": {"retrieved_count": 6}}) is None
    assert _retrieved_from_trace({"graph_trace": {"citations": [{"chunk_id": "c"}]}}) is None


@pytest.mark.asyncio
async def test_runner_reads_graph_retrieval_envelope(tmp_path: Path) -> None:
    """The graph's new ``retrieval`` envelope is the authoritative ranking."""
    case = _case()
    response = _response(1)
    ranking = ["a", "b", "c", "d"]  # full ranking, beyond the compact top-10 preview
    traces = {
        response.trace_id: {
            "graph_trace": {
                "retrieval": {
                    "retrieved_chunk_ids": ranking,
                    "retrieved": [{"chunk_id": chunk_id} for chunk_id in ranking[:10]],
                }
            }
        }
    }
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(traces),
        _settings(tmp_path),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.per_item[0]["retrieved_chunk_ids"] == ranking
    assert report.metrics["recall@k"] == 1.0
    assert report.metrics["mrr"] == 0.5
    assert report.metrics["ndcg@k"] is not None
    assert report.metrics["n_recall@k"] == report.metrics["n_mrr"] == 1
    assert report.config["retrieval_metrics_available"] == 1


def test_runner_rejects_unsupported_concurrency(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="concurrency"):
        EvaluationRunner(FakeGraph({}), FakeRepo(), _settings(tmp_path), concurrency=3)
    runner = EvaluationRunner(FakeGraph({}), FakeRepo(), _settings(tmp_path))
    with pytest.raises(Exception, match="concurrency"):
        asyncio.run(runner.run([], concurrency=8))


@pytest.mark.asyncio
async def test_clean_real_provider_run_is_not_contaminated(tmp_path: Path) -> None:
    case = _case()
    response = _response(1)
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(_traces(response.trace_id, "gemini")),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.contaminated is False
    assert report.contamination_reason is None
    assert report.provider_mix == {"gemini": 1}
    assert not any(warning.startswith("CONTAMINATED RUN") for warning in report.warnings)


@pytest.mark.asyncio
async def test_mock_answered_case_contaminates_real_run(tmp_path: Path) -> None:
    case = _case()
    response = _response(1)
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(_traces(response.trace_id, "mock")),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.contaminated is True
    assert "q001" in (report.contamination_reason or "")
    assert report.provider_mix == {"mock": 1}
    assert any(warning.startswith("CONTAMINATED RUN") for warning in report.warnings)
    written = json.loads((runner.last_report_path or Path()).read_text(encoding="utf-8"))
    assert written["contaminated"] is True and written["provider_mix"] == {"mock": 1}


@pytest.mark.asyncio
async def test_mock_abstention_without_degraded_flag_contaminates(tmp_path: Path) -> None:
    """q047 pattern: mock executed the case but abstained and was not degraded."""
    case = _case()
    response = QueryResponse(
        answer="I don't have enough reliable evidence in the provided documents to answer that.",
        citations=[],
        confidence=0.0,
        abstained=True,
        validation=ValidationResult(passed=False, reasons=["insufficient evidence"]),
        trace_id="tr_mock_abstain",
        degraded=False,
    )
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(_traces(response.trace_id, "mock")),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.contaminated is True
    assert "q001 (mock abstention)" in (report.contamination_reason or "")
    assert report.provider_mix == {"mock": 1}


@pytest.mark.asyncio
async def test_degraded_abstention_contaminates_real_run(tmp_path: Path) -> None:
    case = _case()
    response = _degraded_response(1)
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(_traces(response.trace_id, None)),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.contaminated is True
    assert "degraded abstentions (provider outage/rate limit)" in (
        report.contamination_reason or ""
    )
    assert "q001" in (report.contamination_reason or "")


@pytest.mark.asyncio
async def test_mock_only_run_is_not_contaminated(tmp_path: Path) -> None:
    case = _case()
    response = _response(1)
    runner = EvaluationRunner(
        FakeGraph({case.query: response}),
        FakeRepo(_traces(response.trace_id, "mock")),
        _settings(tmp_path, primary="mock"),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert report.contaminated is False and report.contamination_reason is None
    assert report.provider_mix == {"mock": 1}


@pytest.mark.asyncio
async def test_retry_degraded_retries_once_then_succeeds(tmp_path: Path) -> None:
    case = _case()
    bad, good = _degraded_response(1), _response(1)
    graph = ReplayGraph({case.query: [bad, good]})
    delays: list[float] = []

    async def no_sleep(seconds: float) -> None:
        delays.append(seconds)

    runner = EvaluationRunner(
        graph,
        FakeRepo(_traces(good.trace_id, "gemini")),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
        retry_degraded=1,
        retry_delay_s=0.0,
        sleep=no_sleep,
    )
    report = await runner.run([case])
    assert graph.counts[case.query] == 2
    assert delays == [0.0]
    assert report.contaminated is False
    assert report.per_item[0]["retry_attempts"] == 1


@pytest.mark.asyncio
async def test_retry_degraded_gives_up_after_n(tmp_path: Path) -> None:
    case = _case()
    bad = _degraded_response(1)
    graph = ReplayGraph({case.query: [bad]})
    delays: list[float] = []

    async def no_sleep(seconds: float) -> None:
        delays.append(seconds)

    runner = EvaluationRunner(
        graph,
        FakeRepo(_traces(bad.trace_id, None)),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
        retry_degraded=2,
        retry_delay_s=0.0,
        sleep=no_sleep,
    )
    report = await runner.run([case])
    assert graph.counts[case.query] == 3
    assert delays == [0.0, 0.0]
    assert report.per_item[0]["retry_attempts"] == 2
    assert report.contaminated is True  # still degraded, so still unusable


@pytest.mark.asyncio
async def test_retry_row_points_at_final_attempt_trace(tmp_path: Path) -> None:
    case = _case()
    bad, good = _degraded_response(1), _response(1)
    graph = ReplayGraph(
        {case.query: [bad, good]},
        trace_ids={case.query: ["tr_first", "tr_final"]},
    )
    traces = {
        "tr_first": {"provider": "mock", "graph_trace": {"retrieved_chunk_ids": ["a"]}},
        "tr_final": {"provider": "gemini", "graph_trace": {"retrieved_chunk_ids": ["b"]}},
    }

    async def no_sleep(seconds: float) -> None:
        return None

    runner = EvaluationRunner(
        graph,
        FakeRepo(traces),
        _settings(tmp_path, primary="gemini"),
        reports_dir=tmp_path / "reports",
        retry_degraded=1,
        retry_delay_s=0.0,
        sleep=no_sleep,
    )
    report = await runner.run([case])
    row = report.per_item[0]
    assert row["retry_attempts"] == 1
    assert row["trace_id"] == "tr_final"
    assert row["provider"] == "gemini"
    assert row["retrieved_chunk_ids"] == ["b"]
    assert report.contaminated is False


@pytest.mark.slow
@pytest.mark.asyncio
async def test_integration_real_graph_hash_embedder_mock_provider(tmp_path: Path) -> None:
    """Offline end-to-end: real indexes + graph, temp corpus, five golden cases."""
    pytest.importorskip("fitz", reason="PyMuPDF is not installed")
    pytest.importorskip("docx", reason="python-docx is not installed")
    pytest.importorskip("bs4", reason="beautifulsoup4 is not installed")
    pytest.importorskip("chromadb", reason="chromadb is not installed")
    import sys

    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from build_golden import ingest_corpus

    from nexora.graph.workflow import build_graph
    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    data_dir = tmp_path / "data"
    ingest_corpus(data_dir)
    settings = Settings(
        data_dir=data_dir,
        embedding_backend="hash",
        llm_primary="mock",
        llm_fallback=["mock"],
    )
    database = init_db(settings.db_path)
    repo = Repository(database)
    graph = build_graph(settings, repo)
    try:
        runner = EvaluationRunner(graph, repo, settings, reports_dir=tmp_path / "reports")
        report = await runner.run(load_dataset(GOLDEN)[:5], persist=False)
        assert report.cases == 5
        assert len(report.per_item) == 5
        assert any(report.metrics[name] is not None for name in metrics.METRIC_NAMES), (
            "no metric could be computed"
        )
    finally:
        await graph.aclose()
        database.close()


@pytest.mark.slow
@pytest.mark.asyncio
async def test_real_graph_yields_retrieval_metrics_for_ten_cases(tmp_path: Path) -> None:
    """Regression: trace persistence must make the three ranking metrics real."""
    for module in ("fitz", "docx", "bs4", "chromadb"):
        pytest.importorskip(module, reason=f"{module} is not installed")
    import sys

    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from build_golden import ingest_corpus

    from nexora.graph.workflow import build_graph
    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    data_dir = tmp_path / "data"
    ingest_corpus(data_dir)
    settings = Settings(
        data_dir=data_dir,
        embedding_backend="hash",
        llm_primary="mock",
        llm_fallback=["mock"],
    )
    database = init_db(settings.db_path)
    graph = build_graph(settings, Repository(database))
    try:
        runner = EvaluationRunner(
            graph, Repository(database), settings, reports_dir=tmp_path / "reports"
        )
        report = await runner.run(load_dataset(GOLDEN)[:10], persist=False)
        for name in ("recall@k", "mrr", "ndcg@k"):
            assert report.metrics[name] is not None, f"{name} is unavailable"
            assert report.metrics[f"n_{name}"] == 10
        assert report.config["retrieval_metrics_available"] == 10
        stored = Repository(database).list_traces(limit=1)[0]
        retrieval = stored["graph_trace"]["retrieval"]
        assert retrieval["retrieved_chunk_ids"]
        assert len(retrieval["retrieved"]) <= 10
        for field in (
            "dense_chunk_ids",
            "sparse_chunk_ids",
            "relevance_scores",
            "rewritten_queries",
            "evidence_sufficient",
            "provider",
            "model",
        ):
            assert field in retrieval
    finally:
        await graph.aclose()
        database.close()
