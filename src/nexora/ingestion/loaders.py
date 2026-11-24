"""Document loaders for PDF, DOCX, TXT, MD and HTML.

Every loader returns a :class:`nexora.models.LoadedDocument` carrying normalized
(untrusted) text and provenance.  Parsing libraries are imported lazily inside
the individual loaders so importing this module never requires them.
"""

from __future__ import annotations

import codecs
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from nexora.core.errors import IngestionError, UnsupportedFileError
from nexora.models import LoadedDocument, PageContent

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TXT_MIME = "text/plain"
MD_MIME = "text/markdown"
HTML_MIME = "text/html"

MIME_BY_EXT: dict[str, str] = {
    ".pdf": PDF_MIME,
    ".docx": DOCX_MIME,
    ".txt": TXT_MIME,
    ".md": MD_MIME,
    ".html": HTML_MIME,
    ".htm": HTML_MIME,
}

MAX_PDF_PAGES = 500
MIN_EXTRACTABLE_CHARS = 20
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE_SPACES = re.compile(r"\s+")


def detect_mime(path: Path) -> str:
    """Detect a supported MIME type from the extension and file signature.

    A file whose bytes contradict its extension (e.g. a PDF named ``.txt``, or
    a plain ZIP renamed ``.docx``) is rejected with ``UnsupportedFileError``.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise UnsupportedFileError(
            f"not a readable file: {file_path.name}",
            details={"filename": file_path.name},
        )
    suffix = file_path.suffix.lower()
    if suffix not in MIME_BY_EXT:
        raise UnsupportedFileError(
            f"unsupported file extension: {suffix or '(none)'}",
            details={"extension": suffix},
        )
    expected = MIME_BY_EXT[suffix]
    try:
        with file_path.open("rb") as handle:
            head = handle.read(2048)
    except OSError as exc:
        raise UnsupportedFileError(
            f"cannot read file: {file_path.name}", details={"error": str(exc)}
        ) from exc

    if expected == PDF_MIME and not head.startswith(b"%PDF-"):
        raise UnsupportedFileError(
            "file content is not a PDF", details={"filename": file_path.name}
        )
    if expected == DOCX_MIME:
        is_docx = False
        if head.startswith(b"PK\x03\x04") and zipfile.is_zipfile(file_path):
            try:
                with zipfile.ZipFile(file_path) as archive:
                    is_docx = "word/document.xml" in archive.namelist()
            except (OSError, zipfile.BadZipFile):
                is_docx = False
        if not is_docx:
            raise UnsupportedFileError(
                "file content is not a DOCX document",
                details={"filename": file_path.name},
            )
    if expected in (TXT_MIME, MD_MIME, HTML_MIME):
        binary_signature = (
            head.startswith(b"%PDF-")
            or head.startswith(b"PK\x03\x04")
            or head.startswith(codecs.BOM_UTF16_LE)
            or head.startswith(codecs.BOM_UTF16_BE)
            or b"\x00" in head
        )
        if binary_signature:
            raise UnsupportedFileError(
                "text file contains binary data contradicting its extension",
                details={"filename": file_path.name},
            )
    return expected


def _normalize_text(text: str) -> str:
    """NFKC-normalize, drop control chars, unify newlines, collapse blank lines."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        char
        for char in text
        if char in "\n\t" or (ord(char) >= 32 and ord(char) != 127)
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _decode_text(data: bytes) -> str:
    """Decode text with BOM awareness and progressively permissive fallbacks."""

    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    if data.startswith(codecs.BOM_UTF8):
        encodings = ["utf-8-sig", *encodings]
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")  # pragma: no cover - unreachable


def _build_document(path: Path, mime: str, pages: list[PageContent]) -> LoadedDocument:
    cleaned = [
        PageContent(
            page=page.page,
            text=_normalize_text(page.text),
            section=page.section.strip() if page.section else None,
        )
        for page in pages
        if page.text and page.text.strip()
    ]
    if not cleaned:
        raise IngestionError(
            "no extractable text: OCR is not supported",
            details={"filename": path.name, "hint": "text-based documents only"},
        )
    return LoadedDocument(
        filename=path.name,
        mime=mime,
        pages=cleaned,
        metadata={"extension": path.suffix.lower()},
    )


def _pdf_section(page: object) -> str | None:
    """Find a heading candidate using per-page font-size analysis."""

    try:
        data = page.get_text("dict")  # type: ignore[attr-defined]
    except Exception:
        return None
    counts: Counter[float] = Counter()
    spans: list[tuple[float, str]] = []
    try:
        blocks = data.get("blocks", [])
        for block in blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = str(span.get("text", "")).strip()
                    if not text:
                        continue
                    size = round(float(span.get("size", 0.0)), 1)
                    counts[size] += 1
                    spans.append((size, text))
    except (AttributeError, TypeError, ValueError):
        return None
    if not counts:
        return None
    # Most frequent size wins; ties prefer the smaller (body) font size.
    body_size = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    larger = [size for size in counts if size > body_size + 0.5]
    if not larger:
        return None
    heading_size = max(larger)
    for size, text in spans:
        if size == heading_size and len(text) <= 200:
            return text
    return None


def _load_pdf(path: Path, mime: str) -> LoadedDocument:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dependency is installed
        raise IngestionError("PyMuPDF is required to read PDF files") from exc

    try:
        document = fitz.open(str(path))
    except Exception as exc:
        raise IngestionError(
            f"could not open PDF: {path.name}", details={"error": str(exc)}
        ) from exc

    pages: list[PageContent] = []
    try:
        if document.is_encrypted:
            raise IngestionError(
                "encrypted PDFs are not supported",
                details={"filename": path.name},
            )
        if document.page_count > MAX_PDF_PAGES:
            raise IngestionError(
                f"PDF exceeds the {MAX_PDF_PAGES}-page limit",
                details={"pages": document.page_count},
            )
        for index in range(document.page_count):
            try:
                page = document.load_page(index)
                text = page.get_text("text") or ""
            except Exception as exc:  # a broken page must not abort the document
                raise IngestionError(
                    f"could not extract PDF page {index + 1}",
                    details={"error": str(exc)},
                ) from exc
            if not text.strip():
                continue
            pages.append(
                PageContent(
                    page=index + 1,
                    text=_normalize_text(text),
                    section=_pdf_section(page),
                )
            )
    finally:
        document.close()

    if sum(len(page.text) for page in pages) < MIN_EXTRACTABLE_CHARS:
        raise IngestionError(
            "no extractable text: the PDF appears to be scanned; OCR is not supported",
            details={"filename": path.name},
        )
    return _build_document(path, mime, pages)


def _load_docx(path: Path, mime: str) -> LoadedDocument:
    try:
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover - dependency is installed
        raise IngestionError("python-docx is required to read DOCX files") from exc

    try:
        document = DocxDocument(str(path))
    except Exception as exc:
        raise IngestionError(
            f"could not open DOCX: {path.name}", details={"error": str(exc)}
        ) from exc

    blocks: list[tuple[str, str]] = []  # ("heading" | "text", content)
    for child in document.element.body.iterchildren():
        kind = child.tag.rsplit("}", 1)[-1]
        if kind == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style_name = paragraph.style.name if paragraph.style is not None else ""
            style_name = (style_name or "").lower()
            if style_name.startswith("heading") or style_name in ("title", "subtitle"):
                blocks.append(("heading", text))
            else:
                blocks.append(("text", text))
        elif kind == "tbl":
            table = Table(child, document)
            rows = [
                " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                for row in table.rows
            ]
            text = "\n".join(row for row in rows if row.strip(" |"))
            if text:
                blocks.append(("text", text))

    pages: list[PageContent] = []
    section: str | None = None
    parts: list[str] = []

    def flush() -> None:
        if parts:
            pages.append(
                PageContent(
                    page=None, text="\n".join(parts), section=section
                )
            )
            parts.clear()

    for kind, text in blocks:
        if kind == "heading":
            flush()
            section = text
        parts.append(text)
    flush()
    return _build_document(path, mime, pages)


def _load_text(path: Path, mime: str, *, markdown: bool) -> LoadedDocument:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestionError(
            f"cannot read file: {path.name}", details={"error": str(exc)}
        ) from exc
    text = _normalize_text(_decode_text(data))
    if not text:
        raise IngestionError("no extractable text", details={"filename": path.name})
    if not markdown:
        return _build_document(path, mime, [PageContent(page=None, text=text)])

    matches = list(_HEADING_RE.finditer(text))
    pages: list[PageContent] = []
    if not matches:
        return _build_document(path, mime, [PageContent(page=None, text=text)])
    preamble = text[: matches[0].start()].strip()
    if preamble:
        pages.append(PageContent(page=None, text=preamble, section=None))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        heading = match.group(2).strip()
        content = "\n".join(part for part in (heading, body) if part)
        if content:
            pages.append(PageContent(page=None, text=content, section=heading))
    return _build_document(path, mime, pages)


def _load_html(path: Path, mime: str) -> LoadedDocument:
    try:
        from bs4 import BeautifulSoup, NavigableString, Tag
    except ImportError as exc:  # pragma: no cover - dependency is installed
        raise IngestionError("BeautifulSoup/lxml is required to read HTML") from exc

    try:
        soup = BeautifulSoup(path.read_bytes(), "lxml")
    except Exception as exc:
        raise IngestionError(
            f"could not parse HTML: {path.name}", details={"error": str(exc)}
        ) from exc
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else None
    state: dict[str, Any] = {"section": title or None, "parts": []}
    pages: list[PageContent] = []

    def flush() -> None:
        parts = state["parts"]
        if any(part.strip() for part in parts):
            pages.append(
                PageContent(
                    page=None,
                    text="\n".join(parts),
                    section=state["section"],
                )
            )
            parts.clear()

    def walk(node: object) -> None:
        for child in node.children:  # type: ignore[attr-defined]
            if isinstance(child, NavigableString):
                content = _SENTENCE_SPACES.sub(" ", str(child)).strip()
                if content:
                    state["parts"].append(content)
            elif isinstance(child, Tag):
                if child.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    flush()
                    heading = _SENTENCE_SPACES.sub(" ", child.get_text(" ", strip=True)).strip()
                    state["section"] = heading or None
                    if heading:
                        state["parts"].append(heading)
                else:
                    walk(child)

    walk(soup.body or soup)
    flush()
    return _build_document(path, mime, pages)


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": lambda path, mime: _load_text(path, mime, markdown=False),
    ".md": lambda path, mime: _load_text(path, mime, markdown=True),
    ".html": _load_html,
    ".htm": _load_html,
}


def load_document(path: Path, mime: str | None = None) -> LoadedDocument:
    """Load a file into a normalized :class:`LoadedDocument`.

    Dispatch is on the file extension; ``mime`` is used for the returned
    document's provenance.  Call :func:`detect_mime` first when content/extension
    consistency must be enforced (the ingestion pipeline does).
    """

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise UnsupportedFileError(
            f"unsupported file extension: {suffix or '(none)'}",
            details={"extension": suffix},
        )
    return loader(file_path, mime or MIME_BY_EXT[suffix])
