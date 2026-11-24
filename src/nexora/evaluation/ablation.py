"""Model-independent retrieval ablation over the golden dataset.

No LLM is called here.  Each case's four retrieval configurations are scored
from the *same* single pass over the dense and sparse legs, so query embedding
happens exactly once per case (the hybrid and rerank rows reuse the dense
candidates).  The three real configurations call the legs directly rather than
going through :class:`~nexora.retrieval.hybrid.HybridRetriever`, which lets us
attribute a win or a loss to one leg and to RRF without confounding them with
generation or rewriting.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from nexora.core.errors import EvaluationError

from . import metrics
from .dataset import GoldenCase

#: The four rows always present in a report (a disabled rerank row is skipped,
#: never omitted).
CONFIGURATIONS = ("dense", "sparse", "hybrid", "hybrid+rerank")

# A metric cell is a rounded float, ``None`` when undefined, or a case count.
_MetricCell = float | int | None
_MetricMap = dict[str, _MetricCell]


class AblationReport(BaseModel):
    """Serializable result of one retrieval ablation run."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    dataset: str | None = None
    cases: int
    k_values: list[int]
    #: ``configurations[config][str(k)]`` -> recall@k / mrr / ndcg@k / n_scored.
    configurations: dict[str, dict[str, _MetricMap]]
    per_case: list[dict[str, Any]] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    #: Configurations that could not run, mapped to the human-readable reason.
    skipped: dict[str, str] = Field(default_factory=dict)
    #: Case ids with recall@5 == 0, per configuration.
    failures: dict[str, list[str]] = Field(default_factory=dict)
    # config -> slice name -> metric key (incl. a ``cases`` count) -> value
    per_difficulty: dict[str, dict[str, dict[str, _MetricMap]]] = Field(default_factory=dict)
    per_tag: dict[str, dict[str, dict[str, _MetricMap]]] = Field(default_factory=dict)
    embedding_backend: str = "unknown"
    chunk_size: int = 0
    chunk_overlap: int = 0
    rrf_k: int = 60
    final_top_k: int = 6
    generated_at: str = ""


def _mean(values: Sequence[_MetricCell]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return round(sum(usable) / len(usable), 4) if usable else None


def _ids_from_dense(raw: Sequence[Any]) -> list[str]:
    return [str(item[0]) for item in raw if item]


def _ids_from_sparse(raw: Sequence[Any]) -> list[str]:
    return [str(item[0]) for item in raw if item]


class RetrievalAblation:
    """Score dense, sparse, RRF hybrid and (optionally) reranked retrieval.

    Parameters mirror the real stack: *retriever* supplies the optional reranker
    and hydration helper, *vector_store* and *bm25* are the two legs called
    directly, and *repo* resolves chunk provenance when reranking is requested.
    """

    def __init__(
        self,
        retriever: Any,
        vector_store: Any,
        bm25: Any,
        settings: Any,
        repo: Any,
        *,
        enable_rerank: bool | None = None,
        dataset: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.vector_store = vector_store
        self.bm25 = bm25
        self.settings = settings
        self.repo = repo
        self.dataset = dataset
        requested = getattr(settings, "enable_rerank", False)
        self.enable_rerank = bool(requested if enable_rerank is None else enable_rerank)

    # --- leg calls --------------------------------------------------------

    @staticmethod
    def _dense_leg(vector_store: Any, query: str, depth: int) -> tuple[list[Any], float]:
        started = time.perf_counter()
        raw = list(vector_store.query(query, top_k=depth, doc_ids=None) or [])
        return raw, (time.perf_counter() - started) * 1000.0

    @staticmethod
    def _sparse_leg(bm25: Any, query: str, depth: int) -> tuple[list[Any], float]:
        started = time.perf_counter()
        raw = list(bm25.search(query, top_k=depth, doc_ids=None) or [])
        return raw, (time.perf_counter() - started) * 1000.0

    def _rerank_ids(self, query: str, hybrid_ids: list[str]) -> list[str]:
        """Reorder fused ids with the configured reranker (no new query embedding)."""
        from nexora.models import RetrievedChunk  # local: keep module import light
        from nexora.retrieval.rerank import get_reranker

        hydrate = getattr(self.retriever, "_hydrate", None)
        if callable(hydrate):
            candidates = list(hydrate(hybrid_ids, {}) or [])
        else:  # pragma: no cover - the real HybridRetriever always has _hydrate
            candidates = []
            chunks = {}
            if self.repo is not None:
                chunks = {
                    chunk.chunk_id: chunk for chunk in self.repo.get_chunks_by_ids(hybrid_ids)
                }
            for chunk_id in hybrid_ids:
                chunk = chunks.get(chunk_id)
                if chunk is None:
                    continue
                candidates.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        text=chunk.text,
                        score=0.0,
                        filename="",
                    )
                )
        reranker = getattr(self.retriever, "reranker", None)
        if reranker is None or getattr(reranker, "name", None) == "none":
            reranker = get_reranker(self.settings)
        reranked = reranker.rerank(query, candidates)
        return [
            getattr(chunk, "chunk_id", "") for chunk in reranked if getattr(chunk, "chunk_id", "")
        ]

    # --- scoring ----------------------------------------------------------

    @staticmethod
    def _score_ranking(
        ranking: Sequence[str], relevant: Sequence[str], k_values: Sequence[int]
    ) -> dict[int, _MetricMap]:
        return {
            k: {
                "recall@k": metrics.recall_at_k(ranking, relevant, k),
                "mrr": metrics.mrr(ranking, relevant),
                "ndcg@k": metrics.ndcg_at_k(ranking, relevant, k),
            }
            for k in k_values
        }

    def _aggregate(
        self,
        rows: list[dict[str, Any]],
        config: str,
        k_values: Sequence[int],
    ) -> dict[str, _MetricMap]:
        """Per-k means over *rows* (``None`` values never count as zero)."""
        result: dict[str, _MetricMap] = {}
        scored = sum(1 for row in rows if row["n_scored"])
        for k in k_values:
            key = str(k)
            cells = [row["scores"][config][k] for row in rows]
            result[key] = {
                "recall@k": _mean([cell["recall@k"] for cell in cells]),
                "mrr": _mean([cell["mrr"] for cell in cells]),
                "ndcg@k": _mean([cell["ndcg@k"] for cell in cells]),
                "n_scored": scored,
            }
        return result

    def _breakdown(
        self,
        rows: list[dict[str, Any]],
        config: str,
        k_values: Sequence[int],
        key: str,
    ) -> dict[str, dict[str, _MetricMap]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            values = row[key] or ["unknown"]
            if isinstance(values, str):
                values = [values]
            for value in values:
                groups.setdefault(str(value), []).append(row)
        result: dict[str, dict[str, _MetricMap]] = {}
        for name, group in groups.items():
            per_k = self._aggregate(group, config, k_values)
            per_k["cases"] = {"cases": len(group)}
            result[name] = per_k
        return result

    # --- entry point ------------------------------------------------------

    def run(
        self,
        cases: Sequence[GoldenCase],
        *,
        k_values: Sequence[int] = (1, 3, 5, 10),
    ) -> AblationReport:
        """Run all configurations over *cases* and return an :class:`AblationReport`."""
        depths = sorted({int(k) for k in k_values if int(k) > 0})
        if not depths:
            raise EvaluationError("k_values must contain at least one positive integer")
        depth = max(depths)
        cases = list(cases)
        rrf_k = int(getattr(self.settings, "rrf_k", 60))
        from nexora.retrieval.hybrid import reciprocal_rank_fusion

        skipped: dict[str, str] = {}
        if not self.enable_rerank:
            skipped["hybrid+rerank"] = (
                "reranking disabled (enable_rerank is false and --rerank was not passed)"
            )
        else:
            try:
                self._rerank_probe()
            except Exception as exc:  # noqa: BLE001 - report a reason, never omit the row
                skipped["hybrid+rerank"] = f"reranker unavailable: {type(exc).__name__}: {exc}"

        timings = {
            name: 0.0
            for name in (*CONFIGURATIONS, "dense_leg", "sparse_leg", "fusion", "rerank", "total")
        }
        rows: list[dict[str, Any]] = []
        wall_start = time.perf_counter()

        for case in cases:
            relevant = list(case.relevant_chunk_ids or [])
            dense_raw, dense_ms = self._dense_leg(self.vector_store, case.query, depth)
            sparse_raw, sparse_ms = self._sparse_leg(self.bm25, case.query, depth)
            dense_ids = _ids_from_dense(dense_raw)
            sparse_ids = _ids_from_sparse(sparse_raw)

            fusion_start = time.perf_counter()
            fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=rrf_k)
            fusion_ms = (time.perf_counter() - fusion_start) * 1000.0
            hybrid_ids = [chunk_id for chunk_id, _ in fused]

            rankings: dict[str, list[str]] = {
                "dense": dense_ids[:depth],
                "sparse": sparse_ids[:depth],
                "hybrid": hybrid_ids[:depth],
            }
            rerank_ms = 0.0
            if "hybrid+rerank" in skipped:
                rankings["hybrid+rerank"] = []
            else:
                rerank_start = time.perf_counter()
                rankings["hybrid+rerank"] = self._rerank_ids(case.query, hybrid_ids)[:depth]
                rerank_ms = (time.perf_counter() - rerank_start) * 1000.0

            scores = {
                config: self._score_ranking(rankings[config], relevant, depths)
                for config in CONFIGURATIONS
            }
            rows.append(
                {
                    "case_id": case.id,
                    "query": case.query,
                    "difficulty": case.difficulty,
                    "tags": list(case.tags),
                    "relevant_chunk_ids": relevant,
                    "n_scored": 1 if relevant else 0,
                    "rankings": rankings,
                    "scores": scores,
                    "recall@5": {
                        config: metrics.recall_at_k(rankings[config], relevant, 5)
                        for config in CONFIGURATIONS
                    },
                }
            )
            timings["dense_leg"] += dense_ms
            timings["sparse_leg"] += sparse_ms
            timings["fusion"] += fusion_ms
            timings["rerank"] += rerank_ms
            timings["dense"] += dense_ms
            timings["sparse"] += sparse_ms
            timings["hybrid"] += dense_ms + sparse_ms + fusion_ms
            if "hybrid+rerank" not in skipped:
                timings["hybrid+rerank"] += dense_ms + sparse_ms + fusion_ms + rerank_ms

        timings["total"] = (time.perf_counter() - wall_start) * 1000.0
        timings = {name: round(value, 4) for name, value in timings.items()}

        configurations: dict[str, dict[str, _MetricMap]] = {}
        failures: dict[str, list[str]] = {}
        per_difficulty: dict[str, dict[str, dict[str, _MetricMap]]] = {}
        per_tag: dict[str, dict[str, dict[str, _MetricMap]]] = {}
        for config in CONFIGURATIONS:
            if config in skipped:
                configurations[config] = {
                    str(k): {
                        "recall@k": None,
                        "mrr": None,
                        "ndcg@k": None,
                        "n_scored": 0,
                    }
                    for k in depths
                }
                continue
            configurations[config] = self._aggregate(rows, config, depths)
            failures[config] = [
                row["case_id"] for row in rows if row["recall@5"].get(config) == 0.0
            ]
            per_difficulty[config] = self._breakdown(rows, config, depths, "difficulty")
            per_tag[config] = self._breakdown(rows, config, depths, "tags")

        embedder = getattr(self.vector_store, "embedder", None)
        backend = getattr(embedder, "name", None) or str(
            getattr(self.settings, "embedding_backend", "unknown")
        )
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return AblationReport(
            run_id=f"ablation_{stamp}_{uuid4().hex[:8]}",
            dataset=self.dataset,
            cases=len(cases),
            k_values=depths,
            configurations=configurations,
            per_case=[
                {
                    key: value
                    for key, value in row.items()
                    if key != "scores"  # scores are already aggregated above
                }
                for row in rows
            ],
            timings_ms=timings,
            skipped=skipped,
            failures=failures,
            per_difficulty=per_difficulty,
            per_tag=per_tag,
            embedding_backend=str(backend),
            chunk_size=int(getattr(self.settings, "chunk_size", 0)),
            chunk_overlap=int(getattr(self.settings, "chunk_overlap", 0)),
            rrf_k=rrf_k,
            final_top_k=int(getattr(self.settings, "final_top_k", 6)),
            generated_at=stamp,
        )

    def _rerank_probe(self) -> None:
        """Fail early with a useful reason when reranking was requested but is unusable."""
        from nexora.retrieval.rerank import get_reranker

        reranker = getattr(self.retriever, "reranker", None)
        if reranker is None or getattr(reranker, "name", None) == "none":
            reranker = get_reranker(self.settings)
        if reranker is None:
            raise RuntimeError("get_reranker returned no reranker")


__all__ = ["CONFIGURATIONS", "AblationReport", "RetrievalAblation"]
