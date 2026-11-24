"""Golden chunk ids resolve to the live corpus instead of silently scoring zero.

The golden JSONL was derived with deterministic ``doc_sample_<hash>`` ids, while
``seed_demo.py`` and UI/API uploads use random ids. These tests cover the
filename-based remap, the ``None``-not-``0.0`` rule and the end-to-end path.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nexora.config import Settings, reset_settings_cache
from nexora.evaluation.dataset import GoldenCase, load_dataset
from nexora.evaluation.resolution import ChunkIdResolver, load_manifest
from nexora.evaluation.runner import EvaluationRunner
from nexora.models import Citation, DocumentMeta, QueryResponse, ValidationResult

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"
MANIFEST = ROOT / "data" / "eval" / "manifest.json"
GOLDEN_DOC = "doc_sample_abc123"
GOLDEN_ID = f"{GOLDEN_DOC}::c0000"
LIVE_ID = "doc_live_random::c0000"


def _case(index: int = 1, *, chunk_ids: list[str] | None = None) -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": f"q{index:03d}",
            "query": f"question {index}",
            "relevant_chunk_ids": [GOLDEN_ID] if chunk_ids is None else chunk_ids,
            "relevant_doc_filenames": ["faq.txt"],
            "expected_answer": "Refunds are available within 30 days.",
            "must_cite_doc_ids": [GOLDEN_DOC],
            "must_cite_filenames": ["faq.txt"],
            "expected_abstain": False,
            "answerable": True,
            "difficulty": "easy",
            "tags": ["billing"],
            "anchor": "30 days",
            "notes": "test",
        }
    )


def _doc(
    doc_id: str,
    filename: str = "faq.txt",
    *,
    chunks: int = 8,
    status: str = "ready",
) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        filename=filename,
        sha256=doc_id,
        mime="text/plain",
        size_bytes=10,
        pages=1,
        chunks=chunks,
        status=status,  # type: ignore[arg-type]
        created_at=datetime.now(UTC),
    )


class FakeRepo:
    """Repository with the three runner-facing methods, all in memory."""

    def __init__(
        self, docs: list[DocumentMeta] | None = None, traces: dict[str, Any] | None = None
    ):
        self.docs = docs or []
        self.traces = traces or {}
        self.saved: list[Any] = []

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[DocumentMeta]:
        return self.docs[offset : offset + limit]

    def get_trace(self, trace_id: str) -> Any:
        return self.traces.get(trace_id)

    def save_eval_run(self, *args: Any, **kwargs: Any) -> None:
        self.saved.append((args, kwargs))


class FakeGraph:
    """Canned responses keyed by query."""

    def __init__(self, responses: dict[str, QueryResponse]) -> None:
        self.responses = responses

    async def answer(self, request: Any) -> QueryResponse:
        return self.responses[request.query]


def _response(index: int, *, retrieved: list[str]) -> QueryResponse:
    return QueryResponse(
        answer="Refunds are available within 30 days.",
        citations=[
            Citation(
                index=1,
                chunk_id=retrieved[0] if retrieved else LIVE_ID,
                doc_id="doc_live_random",
                filename="faq.txt",
                quote="30 days",
            )
        ],
        confidence=0.8,
        abstained=False,
        validation=ValidationResult(passed=True, quote_match_ratio=1.0),
        trace_id=f"tr_{index}",
    )


def _trace(response: QueryResponse, retrieved: list[str]) -> dict[str, Any]:
    return {
        response.trace_id: {
            "graph_trace": {"retrieval": {"retrieved_chunk_ids": retrieved}},
        }
    }


def _write_manifest(tmp_path: Path, *, documents: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "manifest.json"
    payload = {
        "version": 1,
        "chunk_size": 800,
        "chunk_overlap": 120,
        "documents": documents or {GOLDEN_DOC: {"filename": "faq.txt", "chunks": 8}},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _runner(
    tmp_path: Path,
    graph: FakeGraph,
    repo: FakeRepo,
    manifest_path: Path | None,
) -> EvaluationRunner:
    return EvaluationRunner(
        graph,
        repo,
        Settings(data_dir=tmp_path / "data", llm_primary="mock", llm_fallback=["mock"]),
        reports_dir=tmp_path / "reports",
        manifest_path=manifest_path,
    )


def test_resolver_maps_golden_ids_by_filename(tmp_path: Path) -> None:
    resolver = ChunkIdResolver(
        FakeRepo([_doc("doc_live_random")]), load_manifest(_write_manifest(tmp_path))
    )
    assert resolver.manifest_available is True
    resolved = resolver.resolve_case(_case())
    assert resolved.relevant_chunk_ids == [LIVE_ID]
    assert resolved.unresolved_ids == []
    assert resolved.resolved is True
    assert resolved.as_case().relevant_chunk_ids == [LIVE_ID]
    assert resolver.resolve_ratio([_case(), _case(2)]) == 1.0
    assert resolver.warnings == []


@pytest.mark.asyncio
async def test_unresolvable_case_has_none_metrics_not_zeros(tmp_path: Path) -> None:
    """One bad id excludes retrieval metrics but keeps answer metrics."""
    bad_id = "doc_sample_missing::c0002"
    case = _case(chunk_ids=[GOLDEN_ID, bad_id])
    response = _response(1, retrieved=["doc_live_random::c0000"])
    repo = FakeRepo([_doc("doc_live_random")], _trace(response, ["doc_live_random::c0000"]))
    runner = _runner(tmp_path, FakeGraph({case.query: response}), repo, _write_manifest(tmp_path))

    report = await runner.run([case])
    assert report.metrics["recall@k"] is None
    assert report.metrics["mrr"] is None
    assert report.metrics["ndcg@k"] is None
    assert report.metrics["citation_precision"] is None
    assert report.metrics["n_recall@k"] == 0
    assert report.retrieval_resolution == {
        "manifest_available": True,
        "cases_resolved": 0,
        "cases_total": 1,
        "unresolved_chunk_ids": 1,
    }
    assert any("q001" in warning and bad_id in warning for warning in report.warnings)
    row = report.per_item[0]
    assert row["retrieval_metrics_available"] is False
    assert row["retrieval_ids_resolved"] is False
    # Answer-level scoring still happens; the case is not dropped.
    assert row["answer_similarity"] == 1.0


@pytest.mark.asyncio
async def test_all_unresolved_warns_loudly_but_run_completes(tmp_path: Path) -> None:
    cases = [_case(1), _case(2)]
    responses = {case.query: _response(i, retrieved=[LIVE_ID]) for i, case in enumerate(cases, 1)}
    repo = FakeRepo([], {})  # no live document with filename faq.txt
    runner = _runner(tmp_path, FakeGraph(responses), repo, _write_manifest(tmp_path))

    report = await runner.run(cases)
    assert report.cases == 2
    assert len(report.per_item) == 2
    assert all(report.metrics[name] is None for name in ("recall@k", "mrr", "ndcg@k"))
    assert any(warning.startswith("RETRIEVAL IDS UNRESOLVED") for warning in report.warnings)
    assert "build_golden.py" in " ".join(report.warnings)
    assert report.retrieval_resolution["cases_resolved"] == 0
    assert report.retrieval_resolution["cases_total"] == 2


def test_ambiguous_filename_prefers_most_chunks_and_warns(tmp_path: Path) -> None:
    docs = [
        _doc("doc_small", chunks=2),
        _doc("doc_ready_big", chunks=9),
        _doc("doc_failed_big", chunks=20, status="failed"),
    ]
    resolver = ChunkIdResolver(FakeRepo(docs), load_manifest(_write_manifest(tmp_path)))
    assert resolver.resolve_case(_case()).relevant_chunk_ids == ["doc_ready_big::c0000"]
    assert any(
        "ambiguous" in warning and "doc_ready_big" in warning for warning in resolver.warnings
    )


def test_missing_manifest_falls_back_to_identity(tmp_path: Path) -> None:
    missing = tmp_path / "no-manifest.json"
    resolver = ChunkIdResolver(FakeRepo([]), load_manifest(missing))
    assert resolver.manifest_available is False
    resolved = resolver.resolve_case(_case(chunk_ids=["b", "d"]))
    assert resolved.relevant_chunk_ids == ["b", "d"]
    assert resolved.unresolved_ids == []


def test_identity_fallback_detects_absent_ids_when_repo_can_verify(tmp_path: Path) -> None:
    """Identity mapping must not turn a doc-id mismatch into a zero score."""

    class VerifyingRepo(FakeRepo):
        def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Any]:
            return []

    resolver = ChunkIdResolver(VerifyingRepo(), load_manifest(tmp_path / "absent.json"))
    resolved = resolver.resolve_case(_case())
    assert resolved.relevant_chunk_ids == []
    assert resolved.unresolved_ids == [GOLDEN_ID]


@pytest.mark.asyncio
async def test_runner_without_manifest_scores_original_ids(tmp_path: Path) -> None:
    case = _case(chunk_ids=["b", "d"])
    response = _response(1, retrieved=["b"])
    repo = FakeRepo([], _trace(response, ["b"]))
    runner = _runner(tmp_path, FakeGraph({case.query: response}), repo, None)

    report = await runner.run([case])
    assert report.retrieval_resolution["manifest_available"] is False
    assert report.metrics["recall@k"] == 0.5
    assert report.metrics["mrr"] == 1.0
    assert report.warnings == []


@pytest.mark.slow
@pytest.mark.asyncio
async def test_seeded_random_ids_score_against_live_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real graph, hash embeddings, random doc ids from ``seed_demo.py``."""
    for module in ("fitz", "docx", "bs4", "chromadb"):
        pytest.importorskip(module, reason=f"{module} is not installed")
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)

    import seed_demo

    from nexora.graph.workflow import build_graph
    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    data_dir = tmp_path / "data"
    monkeypatch.setenv("NEXORA_EMBEDDING_BACKEND", "hash")
    reset_settings_cache()
    assert seed_demo.main(["--data-dir", str(data_dir)]) == 0
    stats_db = init_db(data_dir / "nexora.db")
    try:
        docs = Repository(stats_db).list_documents(limit=100)
    finally:
        stats_db.close()
    assert len(docs) == 5
    assert all(not doc.doc_id.startswith("doc_sample_") for doc in docs)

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
        runner = EvaluationRunner(
            graph,
            repo,
            settings,
            dataset_path=GOLDEN,
            manifest_path=MANIFEST,
            reports_dir=tmp_path / "reports",
        )
        report = await asyncio.wait_for(
            runner.run(load_dataset(GOLDEN), persist=False), timeout=180
        )
        assert report.retrieval_resolution == {
            "manifest_available": True,
            "cases_resolved": 48,
            "cases_total": 48,
            "unresolved_chunk_ids": 0,
        }
        assert report.metrics["recall@k"] is not None
        assert report.metrics["recall@k"] > 0.5
        assert report.metrics["n_recall@k"] == 48
    finally:
        await graph.aclose()
        database.close()
        reset_settings_cache()
