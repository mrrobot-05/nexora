"""Golden-set evaluation runner.

The runner executes each case through the *real* ``NexoraGraph.answer`` pipeline
(mock or live provider, whatever the graph is wired with), times it, computes
:mod:`nexora.evaluation.metrics` and produces a persisted :class:`EvalReport`.

Retrieval ranking ids are read from the persisted trace, never from the
``QueryResponse`` (which intentionally exposes only citations).  The graph
persists the final ranking under ``graph_trace['retrieval']['retrieved_chunk_ids']``;
older traces that carry ``retrieved`` / ``retrieved_chunk_ids`` at another level
are still understood.  Citations are **not** treated as the retrieved ranking:
they are a filtered subset and would inflate recall.

The semantic answer metric reuses the graph's existing embedder (the
``get_embedder(settings)`` instance shared by ``build_index_stack``) and caches
it for the whole run.  If no embedder can be reached or it raises, the metric is
``None`` and the run continues.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from nexora.core.errors import EvaluationError
from nexora.core.logging import get_logger
from nexora.models import QueryRequest

from . import metrics
from .dataset import GoldenCase, filter_cases, load_dataset
from .resolution import DEFAULT_MANIFEST_PATH, ChunkIdResolver, load_manifest

logger = get_logger(__name__)

#: Supported concurrency values.  One is the default: free-tier providers have
#: tight rate limits and sequential runs keep ordering and timings comparable.
SUPPORTED_CONCURRENCY = (1, 2, 4)

#: Caller-supplied run ids are also used as JSON report file names, so they must
#: stay short, filesystem-safe and free of path separators.
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

#: Trace keys known to hold the *ordered retrieved ranking* (not citations).
_RETRIEVAL_KEYS = (
    "retrieved",
    "retrieved_chunks",
    "retrieved_chunk_ids",
    "retrieval_chunk_ids",
    "top_chunk_ids",
    "retrieval",  # graph_trace['retrieval'] diagnostic envelope
)

#: Attribute paths checked, in order, for an embedder already owned by the
#: caller (graph facade, API AppState retriever, index stacks).  Reusing one of
#: these avoids building a second model instance for evaluation.
_EMBEDDER_PATHS = (
    "embedder",
    "nodes.retriever.embedder",
    "nodes.retriever.vector_store.embedder",
    "retriever.embedder",
    "indexer.vector_store.embedder",
    "vector_store.embedder",
)


def _read_path(value: Any, path: str) -> Any:
    """Follow a dotted attribute path, returning ``None`` if it is not there."""
    for part in path.split("."):
        if value is None:
            return None
        value = getattr(value, part, None)
    return value


class EvalReport(BaseModel):
    """Serializable summary of one evaluation run (also stored in SQLite)."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    name: str
    dataset: str | None = None
    cases: int
    started_at: str
    duration_ms: float
    metrics: dict[str, Any]
    per_item: list[dict[str, Any]] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    retrieval_resolution: dict[str, Any] = Field(default_factory=dict)


def _extract_chunk_ids(value: Any, depth: int = 0) -> list[str] | None:
    """Pull ordered chunk ids out of a trace value; ``None`` means 'not present'.

    Handles ``RetrievedChunk`` models, dicts with ``chunk_id``, and lists of
    either.  Recursion is shallow and bounded to avoid walking unrelated spans.
    """
    if depth > 4 or value is None:
        return None
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, Mapping):
        chunk_id = value.get("chunk_id") or value.get("id")
        if isinstance(chunk_id, str) and chunk_id:
            return [chunk_id]
        for key in _RETRIEVAL_KEYS:
            if key in value:
                found = _extract_chunk_ids(value[key], depth + 1)
                if found is not None:
                    return found
        return None
    collected: list[str] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _extract_chunk_ids(item, depth + 1)
            if found is not None:
                collected.extend(found)
        return collected
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            chunk_id = getattr(item, "chunk_id", None)
            if isinstance(chunk_id, str):
                collected.append(chunk_id)
        return collected
    return None


def _retrieved_from_trace(trace: Any) -> list[str] | None:
    """Find the ordered retrieved ids in a stored trace, if they are there."""
    if not isinstance(trace, Mapping):
        return None
    graph = trace.get("graph_trace")
    graph = graph if isinstance(graph, Mapping) else {}
    raw_metrics = graph.get("metrics") or trace.get("metrics") or {}
    metrics_map = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    # Prefer the complete final ranking in the graph's retrieval envelope over
    # the compact top-10 ``retrieved`` preview in the same object.
    for source in (graph, trace):
        envelope = source.get("retrieval")
        if isinstance(envelope, Mapping) and "retrieved_chunk_ids" in envelope:
            found = _extract_chunk_ids(envelope["retrieved_chunk_ids"])
            if found is not None:
                return found
    for source in (trace, graph, metrics_map):
        for key in _RETRIEVAL_KEYS:
            if key in source:
                found = _extract_chunk_ids(source[key])
                if found is not None:
                    return found
    for source in (graph, trace):
        spans = source.get("spans") or []
        if not isinstance(spans, (list, tuple)):
            continue
        for span in spans:
            attributes = span.get("attributes") if isinstance(span, Mapping) else None
            if not isinstance(attributes, Mapping):
                continue
            for key in ("retrieved_chunk_ids", "chunk_ids", "retrieved"):
                if key in attributes:
                    found = _extract_chunk_ids(attributes[key])
                    if found is not None:
                        return found
    return None


class EvaluationRunner:
    """Run golden cases through a graph and persist the resulting report.

    Parameters
    ----------
    graph, repo, settings:
        The already-built graph facade, its repository and the (redacted at
        report time) settings object.  The runner never builds either stack.
    dataset_path:
        Optional path recorded in the report and used by :meth:`run_from_file`.
    reports_dir:
        Where to write ``eval_<timestamp>.json``; defaults to ``reports/`` in
        the current working directory.  Tests can point this at a temp dir.
    concurrency:
        ``1`` (default, sequential), ``2`` or ``4``.  Can be overridden per run.
    manifest_path:
        Golden manifest used to remap golden doc ids to live doc ids. Defaults
        to ``manifest.json`` next to *dataset_path*, or the committed one when
        golden-looking ids are passed directly to :meth:`run`.
    embedder:
        Optional pre-built embedder for the semantic answer metric (e.g.
        ``AppState.embedder``).  When omitted, the runner reuses the graph's
        embedder or the one cached by ``get_embedder(settings)``.  Nothing is
        constructed here until :meth:`run` needs it.
    """

    def __init__(
        self,
        graph: Any,
        repo: Any,
        settings: Any,
        *,
        dataset_path: str | Path | None = None,
        reports_dir: str | Path | None = None,
        concurrency: int = 1,
        manifest_path: str | Path | None = None,
        embedder: Any = None,
    ) -> None:
        if concurrency not in SUPPORTED_CONCURRENCY:
            raise EvaluationError(
                f"concurrency must be one of {SUPPORTED_CONCURRENCY}, got {concurrency!r}",
                details={"concurrency": concurrency},
            )
        self.graph = graph
        self.repo = repo
        self.settings = settings
        self.dataset_path = Path(dataset_path) if dataset_path is not None else None
        self.reports_dir = Path(reports_dir) if reports_dir is not None else Path("reports")
        self.concurrency = concurrency
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.last_report_path: Path | None = None
        self.last_report: EvalReport | None = None
        self.embedder: Any = embedder
        self._embedder_resolved = embedder is not None

    # --- semantic embedder plumbing ---------------------------------------

    def _resolve_embedder(self) -> Any:
        """Find one usable embedder and cache it (including a failure as None).

        Preference order: explicit constructor argument, an embedder already
        reachable from the graph/API state, then ``get_embedder(settings)``
        (itself cached per backend/model/dimension, so this is the same object
        the index stack uses).  Any failure is logged and downgraded to
        ``None``: semantic metrics are optional and must not abort a run.
        """
        if self._embedder_resolved:
            return self.embedder
        self._embedder_resolved = True  # resolve once per runner, not per case
        for path in _EMBEDDER_PATHS:
            try:
                candidate = _read_path(self.graph, path)
            except Exception:  # noqa: BLE001 - diagnostic lookup must not fail a run
                continue
            if callable(getattr(candidate, "embed_query", None)):
                self.embedder = candidate
                return candidate
        try:
            from nexora.indexing.embeddings import get_embedder

            candidate = get_embedder(self.settings) if self.settings is not None else None
        except Exception as exc:  # noqa: BLE001 - e.g. unavailable ST backend
            logger.warning("semantic answer metric unavailable: %s", type(exc).__name__)
            candidate = None
        self.embedder = candidate if callable(getattr(candidate, "embed_query", None)) else None
        return self.embedder

    # --- trace plumbing ---------------------------------------------------

    def _trace_from_repo(self, trace_id: str) -> Any:
        try:
            return self.repo.get_trace(trace_id)
        except Exception:  # noqa: BLE001 - missing/corrupt trace is not a case failure
            return None

    def _trace_from_store(self, trace_id: str) -> Any:
        store = getattr(self.graph, "trace_store", None)
        getter = getattr(store, "get", None)
        if getter is None:
            return None
        try:
            return getter(trace_id)
        except Exception:  # noqa: BLE001 - diagnostics must never fail a run
            return None

    def _retrieved_ids(self, trace_id: str) -> list[str] | None:
        """Ordered retrieved chunk ids, or ``None`` when traces do not store them."""
        for trace in (self._trace_from_repo(trace_id), self._trace_from_store(trace_id)):
            found = _retrieved_from_trace(trace)
            if found is not None:
                return found
        return None

    # --- single case ------------------------------------------------------

    async def _run_case(self, case: GoldenCase, embedder: Any = None) -> dict[str, Any]:
        request = QueryRequest(query=case.query)
        error: str | None = None
        response: Any = None
        started = time.perf_counter()
        try:
            response = await self.graph.answer(request)
        except Exception as exc:  # noqa: BLE001 - one bad case must not abort the run
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 4)

        retrieved: list[str] | None = None
        if response is not None:
            trace_id = getattr(response, "trace_id", None) or (
                response.get("trace_id") if isinstance(response, Mapping) else None
            )
            if trace_id:
                retrieved = self._retrieved_ids(str(trace_id))

        return metrics.per_case_report(
            case,
            {
                "response": response,
                "retrieved_chunk_ids": retrieved,
                "latency_ms": latency_ms,
                "error": error,
            },
            embedder=self._resolve_embedder() if embedder is None else embedder,
        )

    async def _notify(
        self,
        on_progress: Any,
        completed: int,
        total: int,
        case: GoldenCase,
        row: dict[str, Any],
    ) -> None:
        if on_progress is None:
            return
        try:
            outcome = on_progress(completed, total, case, row)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception as exc:  # noqa: BLE001 - a broken callback must not abort the run
            logger.warning("evaluation progress callback failed (%s); ignoring", type(exc).__name__)

    # --- id resolution ----------------------------------------------------

    def _resolver(self, cases: Sequence[GoldenCase]) -> ChunkIdResolver:
        """Build the resolver for this run.

        A dataset path (or an explicit override) selects ``manifest.json`` next
        to it. Direct :meth:`run` calls with synthetic ids keep the historical
        identity behaviour; golden-looking ``<doc>::cNNNN`` ids still resolve
        against the committed manifest.
        """
        if self.manifest_path is not None:
            manifest = load_manifest(self.manifest_path)
        elif self.dataset_path is not None:
            manifest = load_manifest(self.dataset_path.parent / "manifest.json")
        elif any("::c" in chunk_id for case in cases for chunk_id in case.relevant_chunk_ids):
            manifest = load_manifest(DEFAULT_MANIFEST_PATH)
        else:
            manifest = None
        return ChunkIdResolver(self.repo, manifest)

    @staticmethod
    def _resolution_warnings(
        resolved: Sequence[Any], *, cases_resolved: int, cases_total: int
    ) -> list[str]:
        """Summarise unresolved ids; lead with a loud banner on total failure."""
        warnings: list[str] = []
        if cases_total and cases_resolved == 0:
            warnings.append(
                "RETRIEVAL IDS UNRESOLVED: golden doc ids do not match the live "
                "corpus and no filename mapping could be applied, so retrieval "
                "metrics are excluded (not scored zero). Regenerate the golden "
                "set and manifest with scripts/build_golden.py, or seed the "
                "corpus with scripts/seed_demo.py --data-dir DIR."
            )
        for item in resolved:
            if item.unresolved_ids:
                preview = ", ".join(item.unresolved_ids[:5])
                more = " ..." if len(item.unresolved_ids) > 5 else ""
                warnings.append(
                    f"case {item.case.id}: {len(item.unresolved_ids)} relevant chunk id(s) "
                    f"could not be resolved against the live corpus: {preview}{more}"
                )
        return warnings

    # --- run --------------------------------------------------------------

    async def run(
        self,
        cases: Sequence[GoldenCase],
        *,
        name: str | None = None,
        persist: bool = True,
        on_progress: Any = None,
        concurrency: int | None = None,
        run_id: str | None = None,
    ) -> EvalReport:
        """Evaluate *cases* and return an :class:`EvalReport`.

        Concurrency is taken from the constructor (``1`` by default) unless
        *concurrency* overrides it.  Cases are always returned in input order
        even when executed concurrently.  Per-case exceptions become ``error``
        rows and never abort the run.

        The report is persisted once via ``repo.save_eval_run(...)`` when
        *persist* is true, and always written to
        ``reports/eval_<timestamp>.json`` (the path is available afterwards as
        ``runner.last_report_path``).  When *run_id* is supplied it must match
        :data:`RUN_ID_PATTERN` and is used verbatim for the report, the
        persisted row and the JSON file name; omitted, the generated id and
        file naming are unchanged.
        """
        limit = self.concurrency if concurrency is None else concurrency
        if limit not in SUPPORTED_CONCURRENCY:
            raise EvaluationError(
                f"concurrency must be one of {SUPPORTED_CONCURRENCY}, got {limit!r}",
                details={"concurrency": limit},
            )
        if run_id is not None and not RUN_ID_PATTERN.fullmatch(run_id):
            raise EvaluationError(
                f"invalid run_id {run_id!r}: expected 1-80 characters from [A-Za-z0-9._-]",
                details={"run_id": run_id},
            )
        cases = list(cases)
        embedder = self._resolve_embedder()  # one instance for every case in the run
        resolver = self._resolver(cases)
        resolved_cases = resolver.resolve_all(cases)
        unresolved_by_index = {
            index for index, item in enumerate(resolved_cases) if not item.resolved
        }
        cases_resolved = len(cases) - len(unresolved_by_index)
        unresolved_ids = sum(len(item.unresolved_ids) for item in resolved_cases)
        resolution = {
            "manifest_available": resolver.manifest_available,
            "cases_resolved": cases_resolved,
            "cases_total": len(cases),
            "unresolved_chunk_ids": unresolved_ids,
        }
        warnings = list(resolver.warnings)
        warnings.extend(
            self._resolution_warnings(
                resolved_cases, cases_resolved=cases_resolved, cases_total=len(cases)
            )
        )

        semaphore = asyncio.Semaphore(limit)
        started_at = datetime.now(UTC)
        wall_start = time.perf_counter()

        async def one(index: int, case: GoldenCase) -> dict[str, Any]:
            async with semaphore:
                row = await self._run_case(resolved_cases[index].as_case(), embedder=embedder)
            if index in unresolved_by_index:
                # An unresolved ground truth is NOT a zero score: exclude the
                # retrieval metrics (and citation precision, which depends on
                # the same ids) instead of silently dragging the mean down.
                for name in ("recall@k", "mrr", "ndcg@k", "citation_precision"):
                    row[name] = None
                row["retrieval_metrics_available"] = False
            row["retrieval_ids_resolved"] = index not in unresolved_by_index
            await self._notify(on_progress, index + 1, len(cases), case, row)
            return row

        rows = await asyncio.gather(*(one(index, case) for index, case in enumerate(cases)))
        duration_ms = round(max(0.0, (time.perf_counter() - wall_start) * 1000.0), 4)
        aggregates = metrics.aggregate(rows)

        redacted: dict[str, Any] = {}
        if self.settings is not None:
            serializer = getattr(self.settings, "redacted", None)
            redacted = dict(serializer()) if callable(serializer) else {}
        redacted.update(
            {
                "dataset_path": str(self.dataset_path) if self.dataset_path else None,
                "concurrency": limit,
                "cases": len(cases),
                "name": name or "golden",
                "retrieval_metrics_available": sum(
                    1 for row in rows if row.get("retrieval_metrics_available")
                ),
                "semantic_metrics_available": embedder is not None,
                "semantic_embedder": (
                    str(getattr(embedder, "name", "")) if embedder is not None else None
                ),
            }
        )
        resolved_run_id = (
            run_id
            if run_id is not None
            else f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:8]}"
        )
        report = EvalReport(
            run_id=resolved_run_id,
            name=name or "golden",
            dataset=str(self.dataset_path) if self.dataset_path else None,
            cases=len(cases),
            started_at=started_at.isoformat(),
            duration_ms=duration_ms,
            metrics=aggregates,
            per_item=rows,
            config=redacted,
            warnings=warnings,
            retrieval_resolution=resolution,
        )
        self.last_report = report

        if persist and self.repo is not None:
            save = getattr(self.repo, "save_eval_run", None)
            if callable(save):
                save(
                    report.run_id,
                    report.name,
                    report.dataset,
                    report.config,
                    report.metrics,
                    report.per_item,
                    created_at=report.started_at,
                    duration_ms=report.duration_ms,
                )

        if run_id is None:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            filename = f"eval_{stamp}.json"
        else:
            filename = f"{resolved_run_id}.json"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        path = self.reports_dir / filename
        path.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.last_report_path = path
        return report

    async def run_from_file(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        persist: bool = True,
        on_progress: Any = None,
        concurrency: int | None = None,
        tags: Sequence[str] | None = None,
        difficulties: Sequence[str] | None = None,
        limit: int | None = None,
        ids: Sequence[str] | None = None,
        run_id: str | None = None,
    ) -> EvalReport:
        """Load, filter and evaluate a golden JSONL file in one call.

        *run_id* is forwarded unchanged to :meth:`run` (and validated there).
        """
        cases = filter_cases(
            load_dataset(path),
            tags=tags,
            difficulties=difficulties,
            limit=limit,
            ids=ids,
        )
        self.dataset_path = Path(path)
        return await self.run(
            cases,
            name=name,
            persist=persist,
            on_progress=on_progress,
            concurrency=concurrency,
            run_id=run_id,
        )


__all__ = ["RUN_ID_PATTERN", "SUPPORTED_CONCURRENCY", "EvalReport", "EvaluationRunner"]
