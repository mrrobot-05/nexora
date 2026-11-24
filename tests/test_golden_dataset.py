"""Integrity tests for the committed demo corpus and derived golden dataset.

The cheap tests read files directly; the slow test re-ingests the corpus through
the real pipeline and rebuilds the golden records in memory to prove that every
stored chunk id is derived rather than hand-written.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"
SAMPLES = ROOT / "data" / "samples"
BUILDER = ROOT / "scripts" / "build_golden.py"

REQUIRED_KEYS = {
    "id": str,
    "query": str,
    "relevant_chunk_ids": list,
    "relevant_doc_filenames": list,
    "expected_answer": str,
    "must_cite_doc_ids": list,
    "must_cite_filenames": list,
    "expected_abstain": bool,
    "answerable": bool,
    "difficulty": str,
    "tags": list,
    "anchor": str,
    "notes": str,
}

SAMPLE_FILENAMES = {
    "employee-handbook.pdf",
    "nexora-product-spec.docx",
    "security-runbook.md",
    "api-reference.html",
    "pricing-faq.txt",
}


def _skip_without_loader_deps() -> None:
    """Skip tests that need the real loaders when optional deps are absent."""
    pytest.importorskip("fitz", reason="PyMuPDF is not installed")
    pytest.importorskip("docx", reason="python-docx is not installed")
    pytest.importorskip("bs4", reason="beautifulsoup4 is not installed")


def _load_builder() -> ModuleType:
    """Import scripts/build_golden.py under a private module name."""
    name = "_nexora_golden_builder_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BUILDER)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        pytest.fail(f"cannot import {BUILDER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def golden_records() -> list[dict[str, object]]:
    assert GOLDEN.is_file(), f"missing {GOLDEN} (run scripts/build_golden.py)"
    records: list[dict[str, object]] = []
    for number, line in enumerate(GOLDEN.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:  # pragma: no cover - failure path
            pytest.fail(f"invalid JSON on golden.jsonl line {number}: {exc}")
    return records


def _raw_sample_text() -> dict[str, str]:
    """Extract raw text through the real loaders (no index, no network)."""
    from nexora.ingestion.loaders import load_document

    return {
        path.name: "\n".join(page.text for page in load_document(path).pages)
        for path in sorted(SAMPLES.iterdir())
        if path.suffix in {".pdf", ".docx", ".md", ".html", ".txt"}
    }


def test_corpus_files_exist() -> None:
    assert SAMPLES.is_dir()
    produced = {
        path.name for path in SAMPLES.iterdir()
        if path.is_file() and not path.name.startswith(".")
    }
    assert produced == SAMPLE_FILENAMES
    for name in SAMPLE_FILENAMES:
        assert (SAMPLES / name).stat().st_size > 0


def test_golden_has_enough_well_formed_records(
    golden_records: list[dict[str, object]],
) -> None:
    assert len(golden_records) >= 40
    assert len(golden_records) <= 50

    ids: list[str] = []
    for record in golden_records:
        assert set(record) == set(REQUIRED_KEYS), f"bad keys for {record.get('id')}"
        for key, expected_type in REQUIRED_KEYS.items():
            value = record[key]
            assert isinstance(value, expected_type), (record.get("id"), key, type(value))
            if expected_type is list:
                assert all(isinstance(item, str) for item in value), (key, value)
        assert record["query"].strip()
        assert record["expected_answer"].strip()
        assert record["difficulty"] in {"easy", "medium", "hard"}
        assert record["tags"]
        assert record["answerable"] is (not record["expected_abstain"])
        ids.append(str(record["id"]))

    assert len(set(ids)) == len(ids), "duplicate case ids"
    numbers = [int(value[1:]) for value in ids if re.fullmatch(r"q\d+", value)]
    assert len(numbers) == len(ids), "ids must look like q001, q002, ..."
    assert numbers == list(range(1, len(ids) + 1)), "ids must be sequential"


def test_chunk_ids_and_citation_filenames_are_real(
    golden_records: list[dict[str, object]],
) -> None:
    for record in golden_records:
        assert record["relevant_chunk_ids"], f"{record['id']} has no chunk ids"
        assert all(str(cid).strip() for cid in record["relevant_chunk_ids"])
        assert len(set(record["relevant_chunk_ids"])) == len(record["relevant_chunk_ids"])
        assert record["must_cite_filenames"], f"{record['id']} has no citation filenames"
        assert set(record["must_cite_filenames"]) <= SAMPLE_FILENAMES
        assert set(record["relevant_doc_filenames"]) <= SAMPLE_FILENAMES
        assert set(record["must_cite_doc_ids"])
        assert set(record["must_cite_filenames"]) == set(record["relevant_doc_filenames"])


def test_every_anchor_appears_in_raw_corpus_text(
    golden_records: list[dict[str, object]],
) -> None:
    _skip_without_loader_deps()
    raw = _raw_sample_text()
    assert set(raw) == SAMPLE_FILENAMES
    for record in golden_records:
        anchor = str(record["anchor"])
        assert anchor.strip(), f"{record['id']} has an empty anchor"
        owners = [name for name, text in raw.items() if anchor in text]
        assert owners, f"{record['id']}: anchor {anchor!r} is absent from the corpus"
        assert set(record["relevant_doc_filenames"]) & set(owners), (
            f"{record['id']}: anchor not found in any cited document"
        )


def test_required_distributions(golden_records: list[dict[str, object]]) -> None:
    assert sum(bool(r["expected_abstain"]) for r in golden_records) >= 4
    assert sum(r["difficulty"] == "hard" for r in golden_records) >= 6
    assert len({tag for r in golden_records for tag in r["tags"]}) >= 3
    covered = {name for r in golden_records for name in r["relevant_doc_filenames"]}
    assert covered == SAMPLE_FILENAMES, "every document needs at least one case"
    abstain_ids = [r["id"] for r in golden_records if r["expected_abstain"]]
    assert "q040" in abstain_ids, "the Germany parental-leave abstention case is required"


def test_builder_import_has_no_side_effects() -> None:
    before = (GOLDEN.read_bytes(), GOLDEN.stat().st_mtime_ns)
    module = _load_builder()
    assert callable(module.main)
    after = (GOLDEN.read_bytes(), GOLDEN.stat().st_mtime_ns)
    assert before == after, "importing build_golden.py wrote to golden.jsonl"

    source = BUILDER.read_text(encoding="utf-8")
    assert re.search(r'if\s+__name__\s*==\s*["\']__main__["\']\s*:', source)
    assert f"__name__" in source and "raise SystemExit(main())" in source


@pytest.mark.slow
def test_full_rebuild_reproduces_committed_golden(
    golden_records: list[dict[str, object]],
) -> None:
    """Ingest the corpus and re-derive every chunk id; compare to committed JSONL."""
    _skip_without_loader_deps()
    module = _load_builder()
    rebuilt = module.build(write=False, verbose=False)
    assert rebuilt == [dict(record) for record in golden_records]


@pytest.mark.slow
def test_rebuilt_chunk_ids_resolve_to_anchor_text(
    golden_records: list[dict[str, object]],
) -> None:
    """Every committed chunk id must be derivable from a fresh real ingestion."""
    _skip_without_loader_deps()
    module = _load_builder()
    import tempfile
    from contextlib import suppress
    from pathlib import Path as _Path
    import shutil

    tmp = _Path(tempfile.mkdtemp(prefix="nexora-golden-test-"))
    try:
        chunks_by_file, _ = module.ingest_corpus(tmp)
        by_id = {chunk.chunk_id: chunk for chunks in chunks_by_file.values() for chunk in chunks}
        for record in golden_records:
            for chunk_id in record["relevant_chunk_ids"]:
                assert chunk_id in by_id, f"{chunk_id} was not produced by ingestion"
                assert str(record["anchor"]) in by_id[chunk_id].text or any(
                    anchor in by_id[chunk_id].text
                    for anchor in _case_anchors(module, record["id"])
                )
    finally:
        with suppress(Exception):
            shutil.rmtree(tmp, ignore_errors=True)


def _case_anchors(module: ModuleType, case_id: str) -> list[str]:
    """Extra anchors for multi-hop cases, mirrored from the builder's case list."""
    for case in module.CASES:
        if case["id"] == case_id:
            return [str(value) for value in case.get("anchors", [])]
    return []
