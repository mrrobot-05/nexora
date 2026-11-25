"""CLI: run the golden evaluation set against the real agentic RAG graph.

Examples (PowerShell, from the repository root)::

    $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts/run_eval.py --provider mock --limit 48
    $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts/run_eval.py --tag security --json

The CLI builds settings, SQLite repository, index stack and graph itself.  If
the repository is empty, the five bundled sample documents are ingested through
``build_golden.ingest_corpus``. Golden chunk ids are resolved to the *live* doc
ids using ``data/eval/manifest.json`` (filename -> golden doc id), so a corpus
seeded by ``seed_demo.py`` or uploaded through the UI/API scores identically.
Use ``--data-dir DIR`` to evaluate a specific corpus and ``--allow-unresolved``
only if you deliberately accept excluded retrieval metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = str(Path(__file__).resolve().parent)
_SRC = str(ROOT / "src")
for _entry in (_SCRIPTS, _SRC):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

DEFAULT_DATASET = ROOT / "data" / "eval" / "golden.jsonl"


def build_parser() -> argparse.ArgumentParser:
    """Argument parser shared by ``main`` and CLI tests."""
    parser = argparse.ArgumentParser(
        prog="run_eval",
        description="Evaluate Nexora against the golden JSONL dataset (offline mock by default).",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="golden JSONL path")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="set NEXORA_DATA_DIR for this run (relative paths resolve from the repo root)",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate at most N cases")
    parser.add_argument(
        "--tag", action="append", default=None, help="tag filter (repeatable, OR semantics)"
    )
    parser.add_argument(
        "--difficulty", action="append", default=None, help="difficulty filter (repeatable)"
    )
    parser.add_argument(
        "--ids",
        default=None,
        help=(
            "comma-separated golden case ids (e.g. q001,q003); intersects with "
            "--tag/--difficulty and is applied before --limit"
        ),
    )
    parser.add_argument("--name", default=None, help="human-readable run name")
    parser.add_argument(
        "--json", action="store_true", help="print only a machine-readable JSON summary to stdout"
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress and ASCII report")
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="cases in flight (default 1: free-tier quota and determinism)",
    )
    parser.add_argument(
        "--provider", default=None, help="override NEXORA_LLM_PRIMARY before building the graph"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="set NEXORA_ENABLE_RERANK=true before building the graph (offline cross-encoder)",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="ingest data/samples/ into the real data dir before evaluating",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=0.0,
        help="non-zero exit when the chosen metric is below this threshold (default 0.0)",
    )
    parser.add_argument("--fail-metric", default="recall@k", help="metric checked by --fail-under")
    parser.add_argument(
        "--fail-on-contamination",
        action="store_true",
        help="exit non-zero when a real-provider run contains mock or degraded cases",
    )
    parser.add_argument(
        "--retry-degraded",
        type=int,
        default=0,
        help="re-run each degraded case up to N times (default 0; quota-friendly)",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=20.0,
        help="seconds to wait between degraded-case retries (default 20)",
    )
    parser.add_argument(
        "--allow-unresolved",
        action="store_true",
        help="downgrade a wholesale golden-id resolution failure to a warning",
    )
    return parser


def parse_case_ids(raw: str | None, cases: list[Any]) -> list[str] | None:
    """Parse ``--ids`` and reject empty or unknown ids before any graph work."""
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError("--ids requires a comma-separated list of case ids")
    ids = [part.strip() for part in raw.split(",")]
    if any(not value for value in ids):
        raise ValueError("empty case id in --ids")
    known = {case.id for case in cases}
    unknown = [value for value in ids if value not in known]
    if unknown:
        raise ValueError(f"unknown case id(s) in --ids: {', '.join(unknown)}")
    return list(dict.fromkeys(ids))


def _build_stack(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    """Build settings, repo, indexes and graph; seed samples when needed."""
    from nexora.config import Settings, reset_settings_cache
    from nexora.graph.workflow import build_graph
    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    if args.provider:
        os.environ["NEXORA_LLM_PRIMARY"] = args.provider
    # The golden set was derived with the offline hash embedder.  Unless the
    # operator explicitly configured another backend, keep the whole run
    # network-free (no sentence-transformers weight download) and fingerprint-
    # compatible with those chunks.
    os.environ.setdefault("NEXORA_EMBEDDING_BACKEND", "hash")
    reset_settings_cache()
    settings = Settings()
    database = init_db(settings.db_path)
    repo = Repository(database)

    documents = repo.document_stats().get("documents", 0)
    note = None
    if args.seed_demo or not documents:
        if documents:
            note = "demo corpus already indexed; --seed-demo is a no-op on a populated db"
        else:
            from build_golden import ingest_corpus

            ingest_corpus(settings.data_dir)
            documents = repo.document_stats().get("documents", 0)
            note = f"indexed {documents} bundled sample documents into {settings.data_dir}"
        if not args.quiet:
            print(f"run_eval: {note}", file=sys.stderr if args.json else sys.stdout)

    graph = build_graph(settings, repo)
    return settings, repo, graph, database


def _format_value(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{float(value):.4f}"


def _optional_mean(values: list[float]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def _print_resolution(report: Any, *, file: Any = None) -> None:
    """Print golden-id coverage before the metrics table, with every warning."""
    out = sys.stdout if file is None else file
    info = dict(getattr(report, "retrieval_resolution", None) or {})
    print("\nGolden id resolution", file=out)
    print(
        f"  manifest: {'yes' if info.get('manifest_available') else 'no'} · "
        f"cases resolved {info.get('cases_resolved', 0)}/{info.get('cases_total', 0)} · "
        f"unresolved ids: {info.get('unresolved_chunk_ids', 0)}",
        file=out,
    )
    for warning in getattr(report, "warnings", None) or []:
        print(f"  WARNING {warning}", file=out)


def _print_human(report: Any, report_path: Path, dataset_path: str, fail_metric: str) -> None:
    """Print an ASCII metrics table, slices, worst cases and the report path."""
    display_metrics = (
        "recall@k",
        "mrr",
        "ndcg@k",
        "citation_precision",
        "citation_recall",
        "faithfulness",
        "answer_similarity",
        "semantic_similarity",
        "answer_containment",
        "numeric_agreement",
        "abstention_accuracy",
        "answer_contains_expected",
    )
    print(f"\nNexora evaluation: {report.name}")
    print(f"  run id    : {report.run_id}")
    print(f"  dataset   : {dataset_path}")
    print(
        f"  cases     : {report.cases}  (answered {report.metrics.get('answered', 0)}, "
        f"abstained {report.metrics.get('abstained', 0)}, "
        f"errors {report.metrics.get('errors', 0)})"
    )
    print(f"  duration  : {report.duration_ms:.4f} ms")
    print(f"  gate      : {fail_metric} >= {_format_value(report.metrics.get(fail_metric))}")

    if getattr(report, "contaminated", False):
        reason = getattr(report, "contamination_reason", None) or "unknown provider contamination"
        mix = getattr(report, "provider_mix", {}) or {}
        print("!" * 78)
        print(f"!! METRICS ARE CONTAMINATED: {reason}. Do not cite these numbers as model quality.")
        print(f"!! provider mix: {mix}")
        print("!" * 78)

    print("\nMetrics")
    print(f"  {'metric':<27} {'value':>12} {'n':>5}")
    print("  " + "-" * 46)
    for name in display_metrics:
        count = report.metrics.get(f"n_{name}")
        print(
            f"  {name:<27} {_format_value(report.metrics.get(name)):>12} "
            f"{str(count if count is not None else '-'):>5}"
        )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.per_item:
        groups[str(row.get("difficulty") or "unknown")].append(row)
    print("\nBy difficulty")
    print(f"  {'level':<10} {'cases':>5} {'pass':>5} {'abst':>5} {'sim':>9} {'abst.acc':>9}")
    print("  " + "-" * 48)
    for level in sorted(groups):
        rows = groups[level]
        sim = _optional_mean([row.get("answer_similarity") for row in rows])
        acc = _optional_mean([row.get("abstention_correct") for row in rows])
        print(
            f"  {level:<10} {len(rows):>5} "
            f"{sum(1 for row in rows if row.get('pass')):>5} "
            f"{sum(1 for row in rows if row.get('abstained')):>5} "
            f"{_format_value(sim):>9} {_format_value(acc):>9}"
        )

    worst = sorted(
        report.per_item,
        key=lambda row: (
            bool(row.get("pass")),
            row.get("answer_similarity") if row.get("answer_similarity") is not None else -1.0,
            str(row.get("id")),
        ),
    )[:5]
    print("\n5 worst cases")
    for row in worst:
        reason = str(row.get("reason") or "no reason recorded")
        if len(reason) > 96:
            reason = reason[:93] + "..."
        answer = str(row.get("answer") or "").replace("\n", " ")
        if len(answer) > 60:
            answer = answer[:57] + "..."
        print(f"  {str(row.get('id')):<7} {str(row.get('difficulty')):<7} {reason}")
        print(f"          answer: {answer!r}")

    print(f"\nReport: {report_path}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    previous_data_dir = os.environ.get("NEXORA_DATA_DIR")
    previous_rerank = os.environ.get("NEXORA_ENABLE_RERANK")
    if args.rerank:
        os.environ["NEXORA_ENABLE_RERANK"] = "true"
    if args.data_dir is not None:
        target = Path(args.data_dir).expanduser()
        if not target.is_absolute():
            target = ROOT / target
        os.environ["NEXORA_DATA_DIR"] = str(target)
    try:
        from nexora.evaluation.dataset import filter_cases, load_dataset
        from nexora.evaluation.runner import EvaluationRunner

        all_cases = load_dataset(args.dataset)
        try:
            wanted_ids = parse_case_ids(args.ids, all_cases)
        except ValueError as exc:
            print(f"run_eval: FAILED: {exc}", file=sys.stderr)
            return 2
        cases = filter_cases(
            all_cases,
            tags=args.tag,
            difficulties=args.difficulty,
            ids=wanted_ids,
            limit=args.limit,
        )
        settings, repo, graph, _database = _build_stack(args)
        runner = EvaluationRunner(
            graph, repo, settings, dataset_path=args.dataset, concurrency=args.concurrency
        )

        def progress(completed: int, total: int, case: Any, row: dict[str, Any]) -> None:
            if not args.quiet and not args.json:
                state = "ok" if row.get("pass") else "FAIL"
                print(f"  [{completed}/{total}] {case.id} {state}", flush=True)

        report = asyncio.run(
            runner.run(
                cases,
                name=args.name,
                on_progress=progress,
                concurrency=args.concurrency,
                retry_degraded=args.retry_degraded,
                retry_delay_s=args.retry_delay,
            )
        )
        report_path = runner.last_report_path or Path("reports")
        resolution = dict(getattr(report, "retrieval_resolution", None) or {})
        wholesale_failure = (
            bool(resolution.get("cases_total")) and resolution.get("cases_resolved") == 0
        )

        # Id resolution is printed BEFORE the metrics table so a zero cannot be
        # mistaken for a measured result. In machine/quiet modes stdout stays
        # clean and the same diagnostics go to stderr.
        resolution_stream = sys.stderr if (args.json or args.quiet) else sys.stdout
        if wholesale_failure and not args.allow_unresolved:
            banner = (
                "!" * 78
                + "\n!! RETRIEVAL IDS UNRESOLVED: golden doc ids do not match this corpus."
                + "\n!! Retrieval metrics are excluded, not zero. Regenerate the golden"
                + "\n!! set and manifest with scripts/build_golden.py, or pass"
                + "\n!! --allow-unresolved to downgrade this failure to a warning."
                + "\n"
                + "!" * 78
            )
            print(banner, file=resolution_stream)
        _print_resolution(report, file=resolution_stream)

        value = report.metrics.get(args.fail_metric)
        failure_reason: str | None = None
        if wholesale_failure and not args.allow_unresolved:
            failure_reason = (
                "RETRIEVAL IDS UNRESOLVED: golden doc ids could not be mapped to "
                "the live corpus (run scripts/build_golden.py, or pass --allow-unresolved)"
            )
        elif value is None:
            if args.fail_under > 0:
                failure_reason = (
                    f"{args.fail_metric} is unavailable (no contributing cases); "
                    f"cannot satisfy --fail-under {args.fail_under}"
                )
        elif float(value) < args.fail_under:
            failure_reason = (
                f"{args.fail_metric}={float(value):.4f} below --fail-under {args.fail_under}"
            )
        if args.fail_on_contamination and getattr(report, "contaminated", False):
            failure_reason = f"CONTAMINATED RUN: {report.contamination_reason}"
        passed = failure_reason is None

        if args.json:
            summary = {
                "run_id": report.run_id,
                "name": report.name,
                "dataset": report.dataset,
                "cases": report.cases,
                "duration_ms": report.duration_ms,
                "metrics": report.metrics,
                "report_path": str(report_path),
                "fail_metric": args.fail_metric,
                "fail_under": args.fail_under,
                "passed": passed,
                "failure_reason": failure_reason,
                "warnings": list(getattr(report, "warnings", None) or []),
                "retrieval_resolution": resolution,
                "provider_mix": dict(getattr(report, "provider_mix", None) or {}),
                "contaminated": bool(getattr(report, "contaminated", False)),
                "contamination_reason": getattr(report, "contamination_reason", None),
                "fail_on_contamination": args.fail_on_contamination,
                "allow_unresolved": args.allow_unresolved,
                "ids_requested": wanted_ids,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif not args.quiet:
            _print_human(report, report_path, str(args.dataset), args.fail_metric)
            if failure_reason:
                print(f"FAIL: {failure_reason}")
        if failure_reason and args.quiet and not args.json:
            print(f"run_eval: FAIL: {failure_reason}", file=sys.stderr)
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001 - CLI must fail loudly, not traceback
        print(f"run_eval: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if previous_data_dir is None:
            os.environ.pop("NEXORA_DATA_DIR", None)
        elif args.data_dir is not None:
            os.environ["NEXORA_DATA_DIR"] = previous_data_dir
        if previous_rerank is None:
            os.environ.pop("NEXORA_ENABLE_RERANK", None)
        else:
            os.environ["NEXORA_ENABLE_RERANK"] = previous_rerank


if __name__ == "__main__":
    raise SystemExit(main())
