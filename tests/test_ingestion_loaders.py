"""Tests for MIME detection and every document loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexora.core.errors import IngestionError, UnsupportedFileError
from nexora.ingestion.loaders import (
    DOCX_MIME,
    HTML_MIME,
    MD_MIME,
    PDF_MIME,
    TXT_MIME,
    detect_mime,
    load_document,
)


def test_detect_mime_by_extension_and_signature(
    sample_txt_file: Path, sample_pdf_file: Path, sample_docx_file: Path
) -> None:
    assert detect_mime(sample_txt_file) == TXT_MIME
    assert detect_mime(sample_pdf_file) == PDF_MIME
    assert detect_mime(sample_docx_file) == DOCX_MIME
    md = sample_txt_file.with_suffix(".md")
    md.write_text("# Heading\n\ntext", encoding="utf-8")
    html = sample_txt_file.with_suffix(".html")
    html.write_text("<html><body>hi</body></html>", encoding="utf-8")
    assert detect_mime(md) == MD_MIME
    assert detect_mime(html) == HTML_MIME


def test_detect_mime_rejects_content_extension_mismatch(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "fake.txt"
    fake_pdf.write_bytes(b"%PDF-1.4\nnot really a text file")
    with pytest.raises(UnsupportedFileError):
        detect_mime(fake_pdf)

    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_text("this is not a docx", encoding="utf-8")
    with pytest.raises(UnsupportedFileError, match="DOCX"):
        detect_mime(fake_docx)

    unknown = tmp_path / "archive.zip"
    unknown.write_bytes(b"PK\x03\x04")
    with pytest.raises(UnsupportedFileError):
        detect_mime(unknown)


def test_pdf_loader_extracts_pages_and_heading(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "policy.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Warranty Policy", fontsize=24)
    page.insert_text(
        (72, 120), "The warranty lasts 12 months from purchase.", fontsize=11
    )
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Refunds are allowed within 30 days.", fontsize=11)
    doc.save(str(path))
    doc.close()

    loaded = load_document(path)
    assert loaded.mime == PDF_MIME
    assert [page.page for page in loaded.pages] == [1, 2]
    assert loaded.pages[0].section == "Warranty Policy"
    assert "12 months" in loaded.text
    assert "30 days" in loaded.text


def test_pdf_loader_reads_two_page_fixture(sample_pdf_file: Path) -> None:
    loaded = load_document(sample_pdf_file)
    assert len(loaded.pages) == 2
    assert [page.page for page in loaded.pages] == [1, 2]
    assert all("warranty lasts 12 months" in page.text for page in loaded.pages)


def test_encrypted_pdf_is_rejected(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "secret.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Confidential material goes here.")
    doc.save(
        str(path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    doc.close()
    with pytest.raises(IngestionError, match="encrypted"):
        load_document(path)


def test_empty_scanned_pdf_is_rejected(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()
    with pytest.raises(IngestionError, match="no extractable text"):
        load_document(path)


def test_docx_loader_tracks_headings_and_tables(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    path = tmp_path / "policy.docx"
    document = docx.Document()
    document.add_heading("Support Policy", level=1)
    document.add_paragraph("Support replies arrive within 24 hours.")
    document.add_heading("Escalation", level=2)
    document.add_paragraph("Escalate unresolved tickets after three days.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Channel"
    table.cell(0, 1).text = "Response time"
    table.cell(1, 0).text = "Email"
    table.cell(1, 1).text = "24 hours"
    document.save(str(path))

    loaded = load_document(path)
    assert loaded.mime == DOCX_MIME
    sections = [page.section for page in loaded.pages]
    assert "Support Policy" in sections
    assert "Escalation" in sections
    assert "Channel | Response time" in loaded.text
    assert "Escalate unresolved tickets" in loaded.text


def test_markdown_loader_splits_headings(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "Intro text before any heading.\n\n"
        "## Returns\nRefunds are allowed within 30 days.\n\n"
        "### Exceptions\nSale items cannot be returned.\n",
        encoding="utf-8",
    )
    loaded = load_document(path)
    assert [page.section for page in loaded.pages] == [
        None,
        "Returns",
        "Exceptions",
    ]
    assert "Intro text" in loaded.pages[0].text
    assert "30 days" in loaded.pages[1].text
    assert all(page.page is None for page in loaded.pages)


def test_html_loader_extracts_title_headings_and_drops_scripts(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><title>Help Center</title><style>.x{}</style></head><body>"
        "<script>alert('bad')</script><noscript>junk</noscript>"
        "<h1>Refund Policy</h1><p>Refunds are allowed within 30 days.</p>"
        "<h2>Contact</h2><p>Email support@example.com.</p>"
        "<iframe>ignored</iframe></body></html>",
        encoding="utf-8",
    )
    loaded = load_document(path)
    assert loaded.mime == HTML_MIME
    assert [page.section for page in loaded.pages] == ["Refund Policy", "Contact"]
    assert "Refunds are allowed within 30 days." in loaded.text
    assert "alert" not in loaded.text
    assert "ignored" not in loaded.text
    assert "Help Center" not in loaded.text  # title is provenance, not body text


def test_text_loader_encoding_fallback_and_normalization(tmp_path: Path) -> None:
    path = tmp_path / "latin.txt"
    path.write_bytes(
        b"Caf\xe9 policy.\x00\n\n\n\n\nRefunds: 30 days.\n\tTabbed text."
    )
    loaded = load_document(path)
    assert "Café" in loaded.text
    assert "\x00" not in loaded.text
    assert "\n\n\n" not in loaded.text
    assert "Tabbed text" in loaded.text
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page is None


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(UnsupportedFileError):
        load_document(path)
