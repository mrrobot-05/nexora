"""Routes to trigger golden-set evaluation runs and inspect their results.

``POST /api/v1/evaluation/run`` returns **202** immediately and executes the
:class:`~nexora.evaluation.runner.EvaluationRunner` in a background asyncio
task.  At most one run may be in flight per application (a second POST gets
409).  Jobs live in ``app.state.nexora.eval_jobs``; completed runs are also
read back from the repository, so a restart does not lose the history.

Request/response models are defined here (not in ``api/schemas.py``) so the
evaluation stage owns its entire HTTP contract.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from nexora.api.deps import AppState, get_state
from nexora.core.errors import EvaluationError
from nexora.core.logging import get_logger
from nexora.evaluation.dataset import DatasetStats, load_dataset
from nexora.evaluation.runner import SUPPORTED_CONCURRENCY, EvaluationRunner

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/evaluation", tags=["evaluation"])

#: Repo-root golden set.  Tests may monkeypatch this to a missing path.
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATASET = REPO_ROOT / "data" / "eval" / "golden.jsonl"

#: How many jobs (running, completed or failed) remain in the in-memory registry.
MAX_JOBS = 10
#: How many case ids the dataset summary exposes to the UI.
IDS_SAMPLE = 10

_METRIC_HELP: dict[str, tuple[str, bool]] = {
    "recall@k": ("Fraction of relevant chunks found in the top-6 retrieved ranking.", True),
    "mrr": ("Reciprocal rank of the first relevant retrieved chunk.", True),
    "ndcg@k": ("Binary-gain nDCG of the top-6 retrieved ranking.", True),
    "citation_precision": ("Fraction of emitted citations whose chunk is relevant.", False),
    "citation_recall": ("Fraction of required documents that were cited.", False),
    "faithfulness": ("Verified-quote ratio from citation validation.", False),
    "answer_similarity": (
        "Lexical (unigram/bigram F1) answer similarity; not semantic truth.",
        False,
    ),
    "abstention_correct": ("Whether the abstain/answer decision matched the golden label.", False),
    "answer_contains_expected": (
        "Whether the answer literally contains the expected answer.",
        False,
    ),
    "abstention_accuracy": ("Mean of abstention_correct over scored cases.", False),
    "latency_p50_ms": ("Nearest-rank median end-to-end case latency.", False),
    "latency_p95_ms": ("Nearest-rank 95th-percentile end-to-end case latency.", False),
}


# --- API models (owned by this route module) -------------------------------


class EvalRunRequest(BaseModel):
    """Body of ``POST /api/v1/evaluation/run``; every field is optional."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, max_length=120)
    limit: int | None = Field(default=None, ge=1, le=10000)
    concurrency: int | None = Field(default=None, ge=1, le=4)


class EvalStartResponse(BaseModel):
    """202 body: the accepted job, which is still running."""

    run_id: str
    status: str = "running"
    started_at: str


class EvalRunItem(BaseModel):
    """One row of ``GET /api/v1/evaluation/runs`` (the UI's ``EvalRun``)."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    name: str = ""
    dataset: str = ""
    cases: int = 0
    created_at: str = ""
    duration_ms: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    status: str | None = None


class EvalRunListResponse(BaseModel):
    items: list[EvalRunItem]


class EvalRunDetail(BaseModel):
    """Full job view; ``metrics`` and ``per_item`` are empty while running."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    status: str
    name: str = ""
    dataset: str = ""
    cases: int = 0
    created_at: str = ""
    duration_ms: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    per_item: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class DatasetSummary(BaseModel):
    path: str
    cases: int
    by_difficulty: dict[str, int]
    by_tag: dict[str, int]
    by_document: dict[str, int]
    ids_sample: list[str]


class MetricDefinition(BaseModel):
    description: str
    retrieval_level: bool


class MetricDefinitionsResponse(BaseModel):
    definitions: dict[str, MetricDefinition]


# --- helpers ---------------------------------------------------------------


def _dataset_path(state: AppState) -> Path:
    """Prefer a dataset inside ``data_dir``; fall back to the committed golden set."""
    local = Path(state.settings.data_dir) / "eval" / "golden.jsonl"
    return local if local.is_file() else Path(DEFAULT_DATASET)


def _registry(state: AppState) -> tuple[dict[str, dict[str, Any]], asyncio.Lock]:
    """Lazily create the per-app job registry and its admission lock."""
    jobs = getattr(state, "eval_jobs", None)
    if not isinstance(jobs, dict):
        jobs = {}
        state.eval_jobs = jobs
    lock = getattr(state, "eval_lock", None)
    if not isinstance(lock, asyncio.Lock):
        lock = asyncio.Lock()
        state.eval_lock = lock
    return jobs, lock


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"eval_{stamp}_{uuid.uuid4().hex[:8]}"


def _trim(jobs: dict[str, dict[str, Any]]) -> None:
    """Keep only the most recent ``MAX_JOBS`` jobs (the running one is newest)."""
    while len(jobs) > MAX_JOBS:
        oldest = next(iter(jobs))
        jobs.pop(oldest, None)


def _persisted_detail(row: dict[str, Any]) -> EvalRunDetail:
    metrics_data = dict(row.get("metrics") or {})
    return EvalRunDetail(
        run_id=str(row.get("run_id") or ""),
        status="complete",
        name=str(row.get("name") or ""),
        dataset=str(row.get("dataset") or ""),
        cases=int(metrics_data.get("cases") or len(row.get("per_item") or []) or 0),
        created_at=str(row.get("created_at") or ""),
        duration_ms=float(row.get("duration_ms") or 0.0),
        metrics=metrics_data,
        per_item=[dict(item) for item in (row.get("per_item") or [])],
        error=None,
    )


async def _execute_job(
    state: AppState,
    job: dict[str, Any],
    dataset_path: Path,
    *,
    name: str | None,
    limit: int | None,
    concurrency: int | None,
) -> None:
    """Run one evaluation off the request path; never let an exception escape."""
    try:
        runner = EvaluationRunner(
            state.graph,
            state.repo,
            state.settings,
            dataset_path=dataset_path,
            reports_dir=Path(state.settings.data_dir) / "reports",
        )
        report = await runner.run_from_file(
            dataset_path,
            name=name,
            limit=limit,
            concurrency=concurrency,
            run_id=str(job["run_id"]),
        )
        job.update(
            status="complete",
            name=report.name,
            dataset=report.dataset or "",
            cases=report.cases,
            created_at=report.started_at,
            duration_ms=report.duration_ms,
            metrics=dict(report.metrics),
            per_item=list(report.per_item),
        )
    except Exception as exc:  # noqa: BLE001 - the job record owns its failure
        job["status"] = "failed"
        job["error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("evaluation run %s failed: %s", job.get("run_id"), job["error"])
    finally:
        job["finished_at"] = _now_iso()


# --- endpoints -------------------------------------------------------------


@router.post(
    "/run",
    response_model=EvalStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a golden-set evaluation in the background",
)
async def start_run(body: EvalRunRequest, request: Request) -> EvalStartResponse:
    """Accept one evaluation run.  Returns 409 when another run is in flight."""
    state = get_state(request)
    jobs, lock = _registry(state)
    concurrency = body.concurrency
    if concurrency is not None and concurrency not in SUPPORTED_CONCURRENCY:
        raise HTTPException(
            status_code=422,
            detail=f"concurrency must be one of {SUPPORTED_CONCURRENCY}",
        )

    dataset_path = _dataset_path(state)
    started_at = _now_iso()
    async with lock:
        if any(job.get("status") == "running" for job in jobs.values()):
            raise HTTPException(
                status_code=409,
                detail="an evaluation run is already in progress",
            )
        run_id = _new_run_id()
        job: dict[str, Any] = {
            "run_id": run_id,
            "status": "running",
            "name": body.name or "golden",
            "dataset": str(dataset_path),
            "cases": body.limit or 0,
            "created_at": started_at,
            "started_at": started_at,
            "finished_at": None,
            "duration_ms": 0.0,
            "metrics": {},
            "per_item": [],
            "error": None,
        }
        jobs[run_id] = job
        _trim(jobs)
        task = asyncio.create_task(
            _execute_job(
                state,
                job,
                dataset_path,
                name=body.name,
                limit=body.limit,
                concurrency=concurrency,
            ),
            name=f"eval-{run_id}",
        )
        job["_task"] = task

    return EvalStartResponse(run_id=run_id, status="running", started_at=started_at)


@router.get("/runs", response_model=EvalRunListResponse, summary="List evaluation runs")
def list_runs(request: Request) -> EvalRunListResponse:
    """Persisted runs, with any in-flight jobs merged at the front."""
    state = get_state(request)
    jobs, _lock = _registry(state)
    items: list[EvalRunItem] = []
    for job in jobs.values():
        if job.get("status") != "running":
            continue
        items.append(
            EvalRunItem(
                run_id=str(job["run_id"]),
                name=str(job.get("name") or ""),
                dataset=str(job.get("dataset") or ""),
                cases=int(job.get("cases") or 0),
                created_at=str(job.get("created_at") or ""),
                duration_ms=float(job.get("duration_ms") or 0.0),
                metrics={},
                status="running",
            )
        )
    repo = state.repo
    if repo is not None:
        for row in repo.list_eval_runs():
            items.append(
                EvalRunItem(
                    run_id=str(row.get("run_id") or ""),
                    name=str(row.get("name") or ""),
                    dataset=str(row.get("dataset") or ""),
                    cases=int(
                        (row.get("metrics") or {}).get("cases")
                        or len(row.get("per_item") or [])
                        or 0
                    ),
                    created_at=str(row.get("created_at") or ""),
                    duration_ms=float(row.get("duration_ms") or 0.0),
                    metrics=dict(row.get("metrics") or {}),
                )
            )
    # De-duplicate: a run can be in the registry and the repository at once.
    seen: set[str] = set()
    unique: list[EvalRunItem] = []
    for item in items:
        if item.run_id in seen:
            continue
        seen.add(item.run_id)
        unique.append(item)
    return EvalRunListResponse(items=unique)


@router.get("/runs/{run_id}", response_model=EvalRunDetail, summary="Get one evaluation run")
def get_run(run_id: str, request: Request) -> EvalRunDetail:
    """Resolve an in-memory job first, then the persisted run."""
    state = get_state(request)
    jobs, _lock = _registry(state)
    job = jobs.get(run_id)
    if job is not None:
        return EvalRunDetail(
            run_id=str(job.get("run_id") or run_id),
            status=str(job.get("status") or "running"),
            name=str(job.get("name") or ""),
            dataset=str(job.get("dataset") or ""),
            cases=int(job.get("cases") or 0),
            created_at=str(job.get("created_at") or ""),
            duration_ms=float(job.get("duration_ms") or 0.0),
            metrics=dict(job.get("metrics") or {}),
            per_item=[dict(item) for item in (job.get("per_item") or [])],
            error=job.get("error"),
        )
    if state.repo is not None:
        try:
            return _persisted_detail(state.repo.get_eval_run(run_id))
        except Exception as exc:  # noqa: BLE001 - NotFoundError and corrupt rows both 404
            logger.debug(
                "evaluation run %s not readable from repository (%s)",
                run_id,
                type(exc).__name__,
            )
    raise HTTPException(status_code=404, detail=f"evaluation run {run_id!r} not found")


@router.get("/dataset", response_model=DatasetSummary, summary="Golden dataset summary")
def dataset_summary(request: Request) -> DatasetSummary:
    """Coverage breakdown for the golden set used by ``POST /run``."""
    path = _dataset_path(get_state(request))
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"golden dataset not found at {path}")
    try:
        cases = load_dataset(path)
    except EvaluationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    stats = DatasetStats.from_cases(cases)
    return DatasetSummary(
        path=str(path),
        cases=stats.cases,
        by_difficulty=dict(stats.by_difficulty),
        by_tag=dict(stats.by_tag),
        by_document=dict(stats.by_doc),
        ids_sample=[case.id for case in cases[:IDS_SAMPLE]],
    )


@router.get(
    "/metrics/definitions",
    response_model=MetricDefinitionsResponse,
    summary="Metric help text for the UI",
)
def metric_definitions() -> MetricDefinitionsResponse:
    """Expose a one-line description and retrieval-level flag per metric."""
    return MetricDefinitionsResponse(
        definitions={
            name: MetricDefinition(description=description, retrieval_level=retrieval_level)
            for name, (description, retrieval_level) in _METRIC_HELP.items()
        }
    )
