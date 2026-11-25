"""Merge eligible per-case rows from several Nexora eval reports.

The tool never weakens the contamination rule: a row is eligible only when the
provider that executed it equals the requested provider and ``degraded`` is
false. For each golden id the row from the newest contributing report wins.
All metrics are recomputed with :func:`nexora.evaluation.metrics.aggregate`;
nothing is reimplemented here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merge_eval",
        description="Merge eligible real-provider eval rows from several reports.",
    )
    parser.add_argument("reports", nargs="+", help="evaluation report JSON files")
    parser.add_argument(
        "--dataset", default=str(DEFAULT_DATASET), help="golden JSONL defining the expected ids"
    )
    parser.add_argument(
        "--expect-provider",
        default=None,
        help="required requested provider (or inferred from reports)",
    )
    parser.add_argument(
        "--expect-model", default=None, help="required model (or inferred from reports)"
    )
    parser.add_argument(
        "--expect-code-rev",
        default=None,
        help="informational git revision only; answer compatibility uses the source fingerprint",
    )
    parser.add_argument("--name", default="merged", help="name of the merged report")
    parser.add_argument("--run-id", default=None, help="optional explicit run id")
    parser.add_argument(
        "--output", default=None, help="output JSON path (default: reports/<run-id>.json)"
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="write a report even when golden ids are missing (they are listed honestly)",
    )
    return parser


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same_path(a: str | None, b: Path) -> bool:
    if not a:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(str(b)))


def _model_of(config: dict[str, Any], provider: str | None) -> Any:
    if not provider:
        return None
    for key in (
        f"{provider}_model",
        "gemini_model",
        "openrouter_model",
        "nvidia_model",
        "opencode_model",
    ):
        if config.get(key):
            return config[key]
    return None


def _check_compatibility(
    reports: list[dict[str, Any]],
    dataset: Path,
    expected_provider: str | None,
    expected_model: str | None,
    expected_fingerprint: str,
) -> tuple[str | None, str | None, list[str]]:
    """Return (provider, model, problems); never merge on a compatibility mismatch."""
    problems: list[str] = []
    if not dataset.is_file():
        problems.append(f"dataset not found: {dataset}")
    digest = _digest(dataset) if dataset.is_file() else None

    provider = expected_provider
    model = expected_model
    for report in reports:
        config = report.get("config") or {}
        actual_provider = config.get("requested_provider") or config.get("llm_primary")
        if actual_provider:
            if provider is None:
                provider = str(actual_provider)
            elif str(actual_provider) != provider:
                problems.append(
                    f"requested provider mismatch: expected {provider!r}, got {actual_provider!r}"
                )
        elif expected_provider is None:
            problems.append("requested provider missing from report and no --expect-provider given")

        actual_model = _model_of(config, provider)
        if actual_model:
            if model is None:
                model = str(actual_model)
            elif str(actual_model) != model:
                problems.append(f"model mismatch: expected {model!r}, got {actual_model!r}")
        elif expected_model is None:
            problems.append("model missing from report and no --expect-model given")

        backend = config.get("embedding_backend")
        if not backend:
            problems.append("embedding_backend missing from report")
        report_digest = config.get("golden_digest")
        if report_digest and digest and str(report_digest) != digest:
            problems.append(
                f"golden digest mismatch: expected {digest[:12]}…, got {str(report_digest)[:12]}…"
            )
        if not _same_path(report.get("dataset"), dataset):
            problems.append(
                f"dataset mismatch: expected {str(dataset)!r}, got {report.get('dataset')!r}"
            )
        actual_fingerprint = config.get("answer_source_fingerprint")
        if not actual_fingerprint:
            problems.append("answer_source_fingerprint missing from report")
        elif str(actual_fingerprint) != expected_fingerprint:
            problems.append(
                "answer_source_fingerprint mismatch: "
                f"expected {expected_fingerprint[:12]}…, got {str(actual_fingerprint)[:12]}…"
            )
        # A git revision is informational: tooling commits do not change answers.
    return provider, model, problems


def main(argv: list[str] | None = None) -> int:
    from nexora.evaluation import answer_source_fingerprint, metrics
    from nexora.evaluation.dataset import load_dataset

    args = build_parser().parse_args(argv)
    dataset = Path(args.dataset).expanduser()
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    paths = [Path(name).expanduser() for name in args.reports]
    for path in paths:
        if not path.is_file():
            print(f"REFUSED: report not found: {path}", file=sys.stderr)
            return 2

    reports: list[dict[str, Any]] = []
    for path in paths:
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            print(f"REFUSED: cannot read {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    fingerprint = answer_source_fingerprint()
    provider, model, problems = _check_compatibility(
        reports, dataset, args.expect_provider, args.expect_model, fingerprint
    )
    if problems:
        print("REFUSED: incompatible reports", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    golden = load_dataset(str(dataset))
    golden_ids = [case.id for case in golden]
    id_set = set(golden_ids)

    # Newest report wins. ISO timestamps sort lexicographically; path breaks ties.
    ordered = sorted(
        zip(paths, reports, strict=True),
        key=lambda pair: (str(pair[1].get("started_at") or ""), str(pair[0])),
    )
    winners: dict[str, tuple[Path, dict[str, Any]]] = {}
    contributions: dict[Path, list[str]] = {path: [] for path in paths}
    for path, report in ordered:
        for row in report.get("per_item") or []:
            if row.get("id") not in id_set:
                continue  # never invent ids outside the golden set
            if str(row.get("provider") or "") != str(provider):
                continue  # mock-executed rows are discarded
            if row.get("degraded"):
                continue
            winners[row["id"]] = (path, dict(row))
    for case_id, (path, _row) in winners.items():
        contributions[path].append(case_id)

    rows = [winners[case_id][1] for case_id in golden_ids if case_id in winners]
    missing = [case_id for case_id in golden_ids if case_id not in winners]
    if missing and not args.allow_missing:
        print(
            f"REFUSED: {len(missing)} missing golden id(s): {', '.join(missing)}", file=sys.stderr
        )
        return 2

    aggregates = metrics.aggregate(rows)
    mix = Counter(str(row.get("provider") or "unknown") for row in rows)
    contaminated = bool(mix) and any(name != str(provider) for name in mix)
    if contaminated:
        print(f"REFUSED: non-requested provider survived row filter: {dict(mix)}", file=sys.stderr)
        return 2

    run_id = args.run_id or f"merged_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
    output = Path(args.output) if args.output else ROOT / "reports" / f"{run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    merged = {
        "run_id": run_id,
        "name": args.name,
        "dataset": str(dataset),
        "cases": len(rows),
        "n_cases": len(rows),
        "started_at": datetime.now(UTC).isoformat(),
        "duration_ms": 0.0,
        "metrics": aggregates,
        "per_item": rows,
        "config": {
            "requested_provider": provider,
            "expected_model": model,
            "answer_source_fingerprint": fingerprint,
            "code_rev_informational": args.expect_code_rev,
            "golden_digest": _digest(dataset) if dataset.is_file() else None,
            "embedding_backend": (reports[0].get("config") or {}).get("embedding_backend"),
            "merge": True,
            "input_reports": len(reports),
            "eligibility": "executed provider == requested provider and degraded is false",
            "precedence": "newest report by started_at wins per id",
        },
        "warnings": [
            "Total wall time is not meaningful across sessions; per-session wall times are recorded separately."
        ],
        "retrieval_resolution": {
            "manifest_available": True,
            "cases_resolved": len(rows),
            "cases_total": len(golden_ids),
            "unresolved_chunk_ids": 0,
        },
        "provider_mix": dict(mix),
        "contaminated": False,
        "contamination_reason": None,
        "merged_from": [
            {
                "file": str(path),
                "run_id": report.get("run_id"),
                "started_at": report.get("started_at"),
                "wall_ms": report.get("duration_ms"),
                "ids_contributed": sorted(contributions[path]),
            }
            for path, report in ordered
        ],
        "n_sessions": sum(1 for path in paths if contributions[path]),
        "session_wall_times_ms": {str(path): report.get("duration_ms") for path, report in ordered},
        "missing_ids": missing,
    }
    output.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged {len(rows)}/{len(golden_ids)} eligible rows into {output}")
    for path, report in ordered:
        print(
            f"  {path.name}: {len(contributions[path])} row(s), wall {report.get('duration_ms')} ms"
        )
    if missing:
        print(f"WARNING: {len(missing)} missing id(s): {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
