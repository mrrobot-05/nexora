"""CLI: model-free dense/sparse/hybrid retrieval ablation on the golden set.

No LLM is used.  The two retrieval legs are called directly and each query is
embedded exactly once; the dense result is reused by the hybrid and rerank rows.

Examples (PowerShell, from the repository root)::

    $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts/run_ablation.py --embedding-backend sentence_transformers
    $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts/run_ablation.py --embedding-backend hash --json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = str(Path(__file__).resolve().parent)
_SRC = str(ROOT / "src")
for _entry in (_SCRIPTS, _SRC):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

DEFAULT_DATASET = ROOT / "data" / "eval" / "golden.jsonl"
DEFAULT_K = (1, 3, 5, 10)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser shared by ``main`` and CLI tests."""
    parser = argparse.ArgumentParser(
        prog="run_ablation",
        description="Compare dense, sparse and RRF-hybrid retrieval without any LLM calls.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="golden JSONL path")
    parser.add_argument("--limit", type=int, default=None, help="evaluate at most N cases")
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=list(DEFAULT_K),
        help="ranks to report (default: 1 3 5 10)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="also score hybrid+rerank (loads the cross-encoder; needs the model cached)",
    )
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument(
        "--out", default=None, help="report path (default reports/ablation_<ts>.json)"
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("sentence_transformers", "hash", "auto"),
        default="sentence_transformers",
        help="dense embedding backend (default: real BGE model)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="index directory; a temp dir is used when omitted",
    )
    return parser


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return str(value)


def _print_report(report: Any, corpus: dict[str, Any], out: Path) -> None:
    """Print an ASCII config×k table, slices, failures, timings and corpus stats."""
    k_values = list(report.k_values)
    columns = [f"recall@{k}" for k in k_values] + ["mrr", f"ndcg@{max(k_values)}", "n_scored"]
    width = max(len(name) for name in columns)
    print(f"\nRetrieval ablation: {report.dataset or 'dataset'}")
    print(
        f"  run {report.run_id} · {report.cases} cases · backend {report.embedding_backend} "
        f"· k={','.join(str(k) for k in k_values)}"
    )
    header = f"  {'config':<16}" + " ".join(f"{name:>{width}}" for name in columns)
    print("\nQuality (mean over scored cases)")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for config, per_k in report.configurations.items():
        if config in report.skipped:
            print(f"  {config:<16} skipped: {report.skipped[config]}")
            continue
        cells = [per_k[str(k)] for k in k_values]
        values = [_fmt(cell.get(name)) for cell in cells for name in ("recall@k",)]
        values += [_fmt(cells[0].get("mrr")), _fmt(cells[-1].get("ndcg@k"))]
        values += [_fmt(cells[0].get("n_scored"))]
        print(f"  {config:<16}" + " ".join(f"{value:>{width}}" for value in values))

    print("\nRecall@5 by difficulty")
    difficulties = sorted(
        {level for config in report.per_difficulty for level in report.per_difficulty[config]}
    )
    if difficulties:
        print(f"  {'config':<16}" + " ".join(f"{level:>9}" for level in difficulties))
        for config, groups in report.per_difficulty.items():
            cells = " ".join(
                f"{_fmt(groups.get(level, {}).get('5', {}).get('recall@k')):>9}"
                for level in difficulties
            )
            print(f"  {config:<16}{cells}")

    print("\nFailures (recall@5 == 0)")
    for config, ids in report.failures.items():
        preview = ", ".join(ids[:8]) + (" ..." if len(ids) > 8 else "")
        print(f"  {config:<16} {len(ids):>3} / {report.cases}  {preview or '(none)'}")

    print("\nAggregate latency (ms, summed over all cases)")
    print(f"  {'configuration':<16} {'total':>12}")
    for config in report.configurations:
        print(f"  {config:<16} {report.timings_ms.get(config, 0.0):>12.4f}")
    print(
        "  legs: dense {dense_leg:.4f} · sparse {sparse_leg:.4f} · fusion {fusion:.4f} · "
        "rerank {rerank:.4f}".format(**report.timings_ms)
    )

    print("\nCorpus")
    for key in ("documents", "chunks", "avg_chunk_tokens", "embedder", "dimension"):
        print(f"  {key:<18} {corpus.get(key, '—')}")
    print(f"\nReport: {out}")


def _corpus_stats(repo: Any, vector_store: Any) -> dict[str, Any]:
    documents = repo.list_documents(limit=1_000_000)
    token_counts = [
        chunk.token_count for document in documents for chunk in repo.get_chunks(document.doc_id)
    ]
    embedder = getattr(vector_store, "embedder", None)
    return {
        "documents": len(documents),
        "chunks": len(token_counts),
        "avg_chunk_tokens": round(sum(token_counts) / len(token_counts), 2)
        if token_counts
        else 0.0,
        "embedder": getattr(embedder, "name", "unknown"),
        "dimension": getattr(embedder, "dimension", 0),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    temp_dir: Path | None = None
    close: list[Any] = []
    previous_rerank = os.environ.get("NEXORA_ENABLE_RERANK")
    # Determine reranking from the flag before settings are built.  When the
    # flag is absent we force it off so an ambient env value cannot silently
    # turn the "skipped" row into a real one.
    os.environ["NEXORA_ENABLE_RERANK"] = "true" if args.rerank else "false"
    try:
        from nexora.config import Settings
        from nexora.evaluation.ablation import RetrievalAblation
        from nexora.evaluation.dataset import filter_cases, load_dataset
        from nexora.indexing.service import build_index_stack
        from nexora.storage.db import init_db
        from nexora.storage.repository import Repository

        cases = filter_cases(load_dataset(args.dataset), limit=args.limit)
        if not cases:
            raise ValueError("the selected dataset has no cases")

        data_dir = Path(args.data_dir) if args.data_dir else None
        if data_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix="nexora-ablation-"))
            data_dir = temp_dir
        settings = Settings(
            data_dir=data_dir,
            embedding_backend=args.embedding_backend,
        )
        database = init_db(settings.db_path)
        close.append(database.close)
        repo = Repository(database)

        if not repo.document_stats().get("documents", 0):
            from build_golden import ingest_corpus

            ingest_corpus(data_dir)
        indexer, retriever = build_index_stack(settings, repo)
        close.append(indexer.vector_store.close)
        corpus = _corpus_stats(repo, indexer.vector_store)

        ablation = RetrievalAblation(
            retriever,
            retriever.vector_store,
            retriever.bm25,
            settings,
            repo,
            dataset=str(args.dataset),
        )
        report = ablation.run(cases, k_values=args.k)

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path(args.out) if args.out else ROOT / "reports" / f"ablation_{stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = report.model_dump(mode="json")
        payload["report_path"] = str(out)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            _print_report(report, corpus, out)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must fail loudly, not traceback
        print(f"run_ablation: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        for closer in reversed(close):
            with suppress(Exception):  # cleanup must never mask the result
                closer()
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        if previous_rerank is None:
            os.environ.pop("NEXORA_ENABLE_RERANK", None)
        else:
            os.environ["NEXORA_ENABLE_RERANK"] = previous_rerank


if __name__ == "__main__":
    raise SystemExit(main())
