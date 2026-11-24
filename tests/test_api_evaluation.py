"""HTTP-level tests for the evaluation API and its background job registry.

The API is exercised with the real hash-embedder / mock-provider graph (no
network). Slow and failing runners are injected at the route module boundary to
make the 409 rule, the running view and failure recovery deterministic.

Every test using ``TestClient`` enters it as a context manager: Starlette only
keeps the portal (and therefore the background tasks) alive inside ``with``.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import nexora.api.routes.evaluation as eval_routes
from frontend.api_client import EvalRun, NexoraClient
from nexora.config import Settings
from nexora.core.errors import EvaluationError
from nexora.evaluation.dataset import load_dataset
from nexora.evaluation.runner import EvalReport, EvaluationRunner
from nexora.models import QueryResponse

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"
RUN_ID_RE = re.compile(r"^eval_[0-9]{8}T[0-9]{6}_[0-9a-f]{8}$")
TERMINAL = {"complete", "failed"}


def _wait(client: Any, run_id: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Poll the detail endpoint until the job reaches a terminal status."""
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/evaluation/runs/{run_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in TERMINAL:
            return last
        time.sleep(0.05)
    pytest.fail(f"evaluation run {run_id} did not finish (last: {last!r})")


def _drain(client: Any, app: Any) -> None:
    """Let every job started by a test settle before the portal is torn down."""
    state = app.state.nexora
    jobs = getattr(state, "eval_jobs", {}) or {}
    for run_id, job in list(jobs.items()):
        if job.get("status") != "running":
            continue
        _wait(client, str(run_id))


@pytest.fixture
def api(api_client_factory):
    """A live TestClient portal around a fully built (offline) app state."""
    client, app = api_client_factory()
    with client:
        try:
            yield client, app
        finally:
            _drain(client, app)


class _SlowRunner:
    """Runner-shaped fake whose job stays running long enough to be observed."""

    delay = 0.5

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def run_from_file(self, path: Any, **kwargs: Any) -> EvalReport:
        await asyncio.sleep(self.delay)
        run_id = str(kwargs.get("run_id") or "eval_fake")
        return EvalReport(
            run_id=run_id,
            name=kwargs.get("name") or "golden",
            dataset=str(path),
            cases=1,
            started_at=datetime.now(UTC).isoformat(),
            duration_ms=1.0,
            metrics={"recall@k": 1.0, "cases": 1},
            per_item=[{"id": "q001", "pass": True}],
        )


class _FailingRunner:
    """Runner-shaped fake that fails immediately, to test failure recovery."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def run_from_file(self, path: Any, **kwargs: Any) -> EvalReport:
        raise RuntimeError("runner exploded")


# --- dataset introspection -------------------------------------------------


def test_dataset_summary_has_48_cases_and_breakdowns(api):
    client, _ = api
    response = client.get("/api/v1/evaluation/dataset")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"path", "cases", "by_difficulty", "by_tag", "by_document", "ids_sample"}
    assert body["cases"] == 48
    assert body["by_difficulty"] == {"easy": 12, "medium": 14, "hard": 22}
    assert sum(body["by_tag"].values()) >= 48
    assert sum(body["by_document"].values()) >= 48
    assert body["ids_sample"][:2] == ["q001", "q002"]
    assert Path(body["path"]).is_file()


def test_missing_dataset_returns_404_not_500(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "DEFAULT_DATASET", Path("/no/such/golden.jsonl"))
    response = client.get("/api/v1/evaluation/dataset")
    assert response.status_code == 404
    assert "golden dataset" in response.json()["error"]["message"]


# --- starting and polling a run -------------------------------------------


def test_post_run_returns_202_with_well_formed_run_id(api):
    client, _ = api
    response = client.post("/api/v1/evaluation/run", json={"name": "smoke", "limit": 3})
    assert response.status_code == 202, response.text
    body = response.json()
    assert set(body) == {"run_id", "status", "started_at"}
    assert RUN_ID_RE.fullmatch(body["run_id"])
    assert body["status"] == "running"
    assert body["started_at"].endswith("+00:00")


def test_polling_reaches_complete_with_real_metrics_and_per_item(api):
    client, _ = api
    started = client.post("/api/v1/evaluation/run", json={"limit": 4}).json()
    run_id = started["run_id"]
    final = _wait(client, run_id)
    assert final["status"] == "complete"
    assert final["run_id"] == run_id
    assert final["name"] == "golden"
    assert final["cases"] == 4
    assert final["metrics"], "expected non-empty aggregate metrics"
    assert final["metrics"]["cases"] == 4
    assert len(final["per_item"]) == 4
    assert final["error"] is None
    assert final["duration_ms"] > 0


def test_running_detail_is_empty_until_finished(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _SlowRunner)
    run_id = client.post("/api/v1/evaluation/run", json={"limit": 2}).json()["run_id"]
    response = client.get(f"/api/v1/evaluation/runs/{run_id}")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "run_id",
        "status",
        "name",
        "dataset",
        "cases",
        "created_at",
        "duration_ms",
        "metrics",
        "per_item",
        "error",
    }
    assert body["status"] == "running"
    assert body["metrics"] == {}
    assert body["per_item"] == []
    assert body["error"] is None
    assert _wait(client, run_id)["status"] == "complete"


def test_second_post_while_running_returns_409(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _SlowRunner)
    first = client.post("/api/v1/evaluation/run", json={"limit": 1})
    assert first.status_code == 202
    second = client.post("/api/v1/evaluation/run", json={"limit": 1})
    assert second.status_code == 409
    assert second.json()["error"]["message"] == "an evaluation run is already in progress"


def test_list_puts_running_jobs_at_the_front(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _SlowRunner)
    runs_before = client.get("/api/v1/evaluation/runs").json()["items"]
    run_id = client.post("/api/v1/evaluation/run", json={"limit": 2}).json()["run_id"]
    items = client.get("/api/v1/evaluation/runs").json()["items"]
    assert items[0]["run_id"] == run_id
    assert items[0]["status"] == "running"
    assert items[0]["metrics"] == {}
    assert len(items) == len(runs_before) + 1


def test_completed_job_remains_queryable(api):
    client, app = api
    run_id = client.post("/api/v1/evaluation/run", json={"limit": 2}).json()["run_id"]
    assert _wait(client, run_id)["status"] == "complete"
    assert app.state.nexora.eval_jobs[run_id]["status"] == "complete"
    again = client.get(f"/api/v1/evaluation/runs/{run_id}")
    assert again.status_code == 200
    assert again.json()["status"] == "complete"


# --- list shape / frontend cross-check ------------------------------------


def test_list_payload_is_accepted_by_frontend_evalrun(api):
    client, _ = api
    run_id = client.post("/api/v1/evaluation/run", json={"name": "ui-contract", "limit": 3}).json()[
        "run_id"
    ]
    _wait(client, run_id)
    items = client.get("/api/v1/evaluation/runs").json()["items"]
    parsed = [EvalRun.from_dict(item) for item in items]
    match = next(run for run in parsed if run.run_id == run_id)
    assert match.name == "ui-contract"
    assert match.cases == 3
    assert match.dataset and match.created_at
    assert match.metrics["cases"] == 3
    assert isinstance(match.duration_ms, float)


def test_unknown_run_id_returns_404(api):
    client, _ = api
    response = client.get("/api/v1/evaluation/runs/eval_does_not_exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


# --- failures and lock release --------------------------------------------


def test_runner_exception_marks_job_failed_and_api_stays_up(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _FailingRunner)
    run_id = client.post("/api/v1/evaluation/run", json={"limit": 1}).json()["run_id"]
    final = _wait(client, run_id)
    assert final["status"] == "failed"
    assert "RuntimeError" in final["error"]
    assert "runner exploded" in final["error"]
    assert client.get("/health").status_code == 200


def test_failed_run_does_not_leave_the_409_lock_held(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _FailingRunner)
    failed_id = client.post("/api/v1/evaluation/run", json={"limit": 1}).json()["run_id"]
    assert _wait(client, failed_id)["status"] == "failed"
    monkeypatch.setattr(eval_routes, "EvaluationRunner", _SlowRunner)
    second = client.post("/api/v1/evaluation/run", json={"limit": 1})
    assert second.status_code == 202
    assert _wait(client, second.json()["run_id"])["status"] == "complete"


# --- metric help text and validation --------------------------------------


def test_metrics_definitions_shape(api):
    client, _ = api
    response = client.get("/api/v1/evaluation/metrics/definitions")
    assert response.status_code == 200
    definitions = response.json()["definitions"]
    for name in ("recall@k", "mrr", "ndcg@k", "citation_precision", "faithfulness"):
        assert name in definitions
        assert set(definitions[name]) == {"description", "retrieval_level"}
        assert definitions[name]["description"]
    assert definitions["recall@k"]["retrieval_level"] is True
    assert definitions["faithfulness"]["retrieval_level"] is False


def test_invalid_concurrency_returns_422(api):
    client, _ = api
    response = client.post("/api/v1/evaluation/run", json={"concurrency": 3})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_non_positive_limit_returns_422(api):
    client, _ = api
    response = client.post("/api/v1/evaluation/run", json={"limit": 0})
    assert response.status_code == 422


# --- frontend client driven through the TestClient transport --------------


def test_frontend_wait_for_eval_driven_against_testclient(api):
    client, _ = api
    frontend = NexoraClient(
        base_url="http://testserver",
        client=client,  # TestClient is an httpx.Client subclass
        sleep=lambda _seconds: None,
    )
    started = frontend.run_eval(name="frontend-client", limit=2)
    assert RUN_ID_RE.fullmatch(started["run_id"])
    final = frontend.wait_for_eval(started["run_id"], poll_s=0.05, timeout_s=30)
    assert final["status"] == "complete"
    assert final["run_id"] == started["run_id"]
    assert final["metrics"] and final["per_item"]


# --- runner-level run_id contract -----------------------------------------


class _CannedGraph:
    async def answer(self, request: Any) -> QueryResponse:
        return QueryResponse(answer="30 days", citations=[], trace_id="tr_synthetic")


class _RecordingRepo:
    def __init__(self) -> None:
        self.saved: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def get_trace(self, trace_id: str) -> None:
        return None

    def save_eval_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.saved.append((args, kwargs))
        return {"run_id": args[0]}


def test_runner_uses_supplied_run_id_for_report_row_and_filename(tmp_path: Path):
    cases = load_dataset(GOLDEN)[:1]
    repo = _RecordingRepo()
    runner = EvaluationRunner(
        _CannedGraph(),
        repo,
        Settings(data_dir=tmp_path / "data", llm_primary="mock", llm_fallback=["mock"]),
        reports_dir=tmp_path / "reports",
    )
    report = asyncio.run(runner.run(cases, name="custom", run_id="custom.run-1"))
    assert report.run_id == "custom.run-1"
    assert repo.saved[0][0][0] == "custom.run-1"
    assert runner.last_report_path is not None
    assert runner.last_report_path.name == "custom.run-1.json"
    assert runner.last_report_path.is_file()


@pytest.mark.parametrize("bad_id", ["../escape", "has space", "x" * 81, "", "a/b"])
def test_runner_rejects_invalid_supplied_run_id(bad_id: str, tmp_path: Path):
    runner = EvaluationRunner(
        _CannedGraph(),
        _RecordingRepo(),
        Settings(data_dir=tmp_path / "data", llm_primary="mock", llm_fallback=["mock"]),
        reports_dir=tmp_path / "reports",
    )
    with pytest.raises(EvaluationError, match="invalid run_id"):
        asyncio.run(runner.run([], run_id=bad_id))
