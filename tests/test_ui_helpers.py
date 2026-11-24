"""Tests for the pure presentation helpers and an AST smoke test of the app."""

from __future__ import annotations

import ast
from pathlib import Path

from frontend.api_client import Citation
from frontend.ui_helpers import (
    build_trace_dataframe,
    confidence_label,
    format_bytes,
    keys_for_deleted_doc,
    provider_tone,
    prune_doc_filter,
    render_markers_to_html,
    status_tone,
    summarise_validation,
)


def test_render_markers_escapes_answer_and_uses_citation_metadata() -> None:
    answer = '<script>alert("x")</script> see [1] and [9]'
    citations = [
        {
            "index": 1,
            "filename": "a&b.pdf",
            "page": 3,
            "quote": "quoted text",
        }
    ]
    rendered = render_markers_to_html(answer, citations)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "&quot;x&quot;" in rendered
    assert 'class="nx-cite"' in rendered
    assert "a&amp;b.pdf" in rendered
    assert "[9]" in rendered  # unknown markers stay literal
    assert ">1</sup>" in rendered


def test_render_markers_contiguous_chips_and_dataclass_citations() -> None:
    citations = [
        Citation(index=1, filename="a.pdf", quote="q"),
        Citation(index=2, filename="b.pdf", quote="q"),
    ]
    rendered = render_markers_to_html("[1][2]", citations)
    assert rendered.count('class="nx-cite"') == 2
    assert "</sup><sup" in rendered
    assert "[1]" not in rendered and "[2]" not in rendered


def test_render_markers_with_no_citations_leaves_text() -> None:
    assert render_markers_to_html("plain [1] text", []) == "plain [1] text"
    assert render_markers_to_html("<b>&</b>", []) == "&lt;b&gt;&amp;&lt;/b&gt;"


def test_format_bytes() -> None:
    assert format_bytes(0) == "0 B"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1536) == "1.5 KB"
    assert format_bytes(2 * 1024 * 1024) == "2.0 MB"
    assert format_bytes(None) == "—"
    assert format_bytes("not-a-number") == "—"
    assert format_bytes(-1) == "—"


def test_status_tone() -> None:
    assert status_tone("ready") == "success"
    assert status_tone("processing") == "warning"
    assert status_tone("pending") == "warning"
    assert status_tone("failed") == "error"
    assert status_tone("unknown-value") == "neutral"


def test_confidence_label_bands() -> None:
    assert confidence_label(0.0) == "low"
    assert confidence_label(0.39) == "low"
    assert confidence_label(0.4) == "medium"
    assert confidence_label(0.69) == "medium"
    assert confidence_label(0.7) == "high"
    assert confidence_label(1.0) == "high"
    assert confidence_label(None) == "low"


def test_build_trace_dataframe_sorts_by_duration() -> None:
    trace = {
        "graph": {
            "parse_query": {"duration_ms": 1.5, "status": "ok", "error": None},
            "retrieve": {"duration_ms": 42.0, "status": "ok", "error": None},
            "validate_citations": {"duration_ms": 7.25, "status": "error", "error": "boom"},
        }
    }
    frame = build_trace_dataframe(trace)
    assert list(frame.columns) == ["node", "duration_ms", "status"]
    assert list(frame["node"]) == ["retrieve", "validate_citations", "parse_query"]
    assert list(frame["duration_ms"]) == [42.0, 7.25, 1.5]


def test_build_trace_dataframe_handles_empty_trace() -> None:
    frame = build_trace_dataframe({})
    assert list(frame.columns) == ["node", "duration_ms", "status"]
    assert frame.empty


def test_summarise_validation() -> None:
    lines = summarise_validation(
        {
            "passed": False,
            "citation_parse_ok": False,
            "quote_match_ratio": 0.83,
            "unsupported_claim_ratio": 0.2,
            "injection_detected": True,
            "reasons": ["quote mismatch", ""],
        }
    )
    assert "Citation markers could not be parsed." in lines
    assert "Quote verification: 83% of quotes matched." in lines
    assert "Unsupported claims: 20% of the answer." in lines
    assert "Prompt injection was detected in retrieved text." in lines
    assert "quote mismatch" in lines
    assert "" not in lines
    assert summarise_validation({"passed": True}) == ["All validation checks passed."]
    assert summarise_validation({}) == []


def test_provider_tone() -> None:
    assert (
        provider_tone({"available": True, "healthy": True, "cooldown_remaining_s": 0}) == "success"
    )
    assert (
        provider_tone({"available": True, "healthy": True, "cooldown_remaining_s": 12}) == "warning"
    )
    assert provider_tone({"available": True, "healthy": False}) == "warning"
    assert provider_tone({"available": False, "healthy": False}) == "neutral"
    assert provider_tone({}) == "neutral"


def test_prune_doc_filter_drops_stale_ids_and_duplicates() -> None:
    existing = {"doc-1", "doc-3"}
    assert prune_doc_filter(["doc-3", "doc-1", "doc-2", "doc-3", "doc-1"], existing) == [
        "doc-3",
        "doc-1",
    ]
    assert prune_doc_filter(["doc-1", "doc-1"], existing) == ["doc-1"]


def test_prune_doc_filter_no_op_and_missing_values() -> None:
    assert prune_doc_filter(["doc-1", "doc-2"], ["doc-2", "doc-1"]) == ["doc-1", "doc-2"]
    assert prune_doc_filter([], ["doc-1"]) == []
    assert prune_doc_filter(None, None) == []
    assert prune_doc_filter(["doc-1"], []) == []


def test_keys_for_deleted_doc_covers_every_per_document_key() -> None:
    keys = keys_for_deleted_doc("doc-1")
    assert keys == [
        "nx_chunks_doc-1",
        "nx_confirm_delete_doc-1",
        "nx_delete_doc-1",
        "nx_load_chunks_doc-1",
    ]
    assert len(keys) == len(set(keys))  # no duplicate keys to pop
    assert keys_for_deleted_doc("doc-1") == keys  # deterministic across calls


def test_app_source_parses_and_uses_no_experimental_apis() -> None:
    path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    assert "st.experimental_" not in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert not (node.value.id == "st" and node.attr.startswith("experimental_")), (
                f"removed experimental API: st.{node.attr}"
            )
