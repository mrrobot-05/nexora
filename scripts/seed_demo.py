"""CLI: ingest bundled sample documents into a fresh local index for demos.

Reads every file in ``data/samples/`` and feeds it through the real
:class:`~nexora.ingestion.pipeline.IngestionService`. Ingestion is idempotent:
a file whose SHA-256 is already in the repository is skipped (dedupe=yes).

Run with::

    python scripts/seed_demo.py [--data-dir DIR] [--reset]

``--reset`` deletes only documents whose filename matches the bundled sample
set, then re-seeds them. Other user documents are left untouched.

No network access is required; set ``NEXORA_EMBEDDING_BACKEND=hash`` for a
fully offline demo, or let the local sentence-transformers model be cached.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = str(Path(__file__).resolve().parent)
_SRC = str(ROOT / "src")
for _entry in (_SCRIPTS, _SRC):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from generate_samples import SAMPLE_FILENAMES  # noqa: E402

from nexora.config import reset_settings_cache  # noqa: E402
from nexora.indexing.service import build_index_stack  # noqa: E402
from nexora.ingestion.pipeline import IngestionService  # noqa: E402
from nexora.storage.db import init_db  # noqa: E402
from nexora.storage.repository import Repository  # noqa: E402

SAMPLES_DIR = ROOT / "data" / "samples"
DEMO_TAGS = ["demo", "sample"]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="override NEXORA_DATA_DIR (relative paths are resolved from the repo root)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete previously seeded demo documents first, then re-seed",
    )
    return parser.parse_args(argv)


def _print_table(rows: list[tuple[str, int, int, str, str]]) -> None:
    width = max((len(row[0]) for row in rows), default=8)
    print(f"\n{'FILE':<{width}}  {'PAGES':>5}  {'CHUNKS':>6}  {'STATUS':<10} DEDUPE")
    print("-" * (width + 36))
    for filename, pages, chunks, status, dedupe in rows:
        print(f"{filename:<{width}}  {pages:>5}  {chunks:>6}  {status:<10} {dedupe}")


def _reset_demo(service: IngestionService, repo: Repository) -> int:
    """Delete only documents matching the bundled sample filenames."""
    sample_names = set(SAMPLE_FILENAMES)
    removed = 0
    for document in repo.list_documents(limit=1_000_000):
        if document.filename in sample_names:
            service.delete_document(document.doc_id)
            removed += 1
    return removed


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not SAMPLES_DIR.is_dir():
        print(f"seed_demo: sample directory not found: {SAMPLES_DIR}", file=sys.stderr)
        return 1
    # Dotfiles such as .gitkeep are placeholders, not documents.
    files = sorted(
        path for path in SAMPLES_DIR.iterdir() if path.is_file() and not path.name.startswith(".")
    )
    if not files:
        print(f"seed_demo: no sample files in {SAMPLES_DIR}", file=sys.stderr)
        return 1

    previous: str | None = os.environ.get("NEXORA_DATA_DIR")
    if args.data_dir is not None:
        target = Path(args.data_dir).expanduser()
        if not target.is_absolute():
            target = ROOT / target
        os.environ["NEXORA_DATA_DIR"] = str(target)
    reset_settings_cache()

    rows: list[tuple[str, int, int, str, str]] = []
    failures: list[str] = []
    try:
        from nexora.config import get_settings

        settings = get_settings()
        database = init_db(settings.db_path)
        repo = Repository(database)
        indexer, _retriever = build_index_stack(settings, repo)
        try:
            service = IngestionService(repo, indexer, settings)
            if args.reset:
                removed = _reset_demo(service, repo)
                print(f"Reset: removed {removed} demo document(s).")

            for path in files:
                try:
                    result = service.ingest_path(path, tags=list(DEMO_TAGS))
                    document = result.document
                    rows.append(
                        (
                            path.name,
                            document.pages,
                            document.chunks,
                            document.status,
                            "yes" if result.dedupe else "no",
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - one bad file must not abort the run
                    failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
                    rows.append((path.name, 0, 0, "FAILED", "-"))
        finally:
            indexer.vector_store.close()  # Windows keeps Chroma file handles open
            database.close()
    except Exception as exc:  # noqa: BLE001 - CLI must fail loudly and clearly
        print(f"seed_demo: FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        reset_settings_cache()
        if previous is None:
            os.environ.pop("NEXORA_DATA_DIR", None)
        else:
            os.environ["NEXORA_DATA_DIR"] = previous

    _print_table(rows)
    ingested = sum(row[4] == "no" for row in rows)
    skipped = sum(row[4] == "yes" for row in rows)
    pages = sum(row[1] for row in rows)
    chunks = sum(row[2] for row in rows)
    print(
        f"\nSummary: {ingested} ingested, {skipped} deduped, "
        f"{len(failures)} failed; {pages} pages, {chunks} chunks."
    )
    print(
        "Note: 'make eval' resolves golden chunk ids to these live documents by "
        "filename via data/eval/manifest.json; random doc ids are expected here."
    )
    for message in failures:
        print(f"  FAILED {message}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
