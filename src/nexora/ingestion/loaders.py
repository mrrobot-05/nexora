"""Document loaders for PDF, DOCX, TXT, MD and HTML.

Contract: load(path, mime) -> list[LoadedPage] with text + page number.
PDF via PyMuPDF, DOCX via python-docx, HTML via BeautifulSoup4+lxml.
Untrusted text is carried verbatim; it is escaped at the rendering boundary.
"""
# TODO(stage-3): implement per-format loaders returning LoadedPage objects.
