"""Tests for filename, upload, path, rate-limit and identifier security."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nexora.core.errors import PayloadTooLargeError, SecurityError, UnsupportedFileError
from nexora.core.security import (
    RateLimiter,
    TokenBucket,
    constant_time_equals,
    escape_html,
    hash_ip,
    safe_path_join,
    sanitize_filename,
    strip_control_chars,
    validate_upload,
)


@pytest.fixture
def settings() -> SimpleNamespace:
    return SimpleNamespace(
        max_upload_mb=1,
        allowed_extensions=[".pdf", ".docx", ".txt", ".md", ".html", ".htm"],
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\system32\\config", "config"),
        ("report.pdf", "report.pdf"),
        ("my report 2024.pdf", "my_report_2024.pdf"),
        ("..hidden-file.txt", "hidden-file.txt"),
        ('a<b>:c"d|e?f*.txt', "abcdef.txt"),
    ],
)
def test_sanitize_filename_basics(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("reserved", ["CON", "PRN", "AUX", "NUL", "COM1", "LPT9"])
def test_sanitize_filename_reserved_device_names(reserved: str) -> None:
    assert sanitize_filename(f"{reserved}.pdf") == f"_{reserved}.pdf"


def test_sanitize_filename_unicode_and_fallback() -> None:
    assert sanitize_filename("Résumé_final.pdf") == "Résumé_final.pdf"
    assert sanitize_filename("///") == "document"
    assert sanitize_filename("...") == "document"


def test_sanitize_filename_caps_length_keeping_extension() -> None:
    name = sanitize_filename("a" * 300 + ".pdf")
    assert len(name) == 120
    assert name.endswith(".pdf")


def test_validate_upload_accepts_real_pdf_and_docx(settings: SimpleNamespace) -> None:
    pdf = validate_upload(
        "policy.pdf",
        1024,
        declared_mime="application/pdf",
        settings=settings,
        content=b"%PDF-1.4\n" + b"x" * 100,
    )
    assert (pdf.extension, pdf.mime) == (".pdf", "application/pdf")
    docx = validate_upload(
        "notes.docx",
        4096,
        settings=settings,
        content=b"PK\x03\x04" + b"word/document.xml" + b"x" * 16,
    )
    assert docx.mime.startswith("application/vnd.openxmlformats")


def test_validate_upload_accepts_plain_text(settings: SimpleNamespace) -> None:
    result = validate_upload(
        "notes.md",
        60,
        declared_mime="text/plain; charset=utf-8",
        settings=settings,
        content=b"# Notes\nRefunds take 30 days.\n",
    )
    assert result.extension == ".md" and result.filename == "notes.md"


def test_validate_upload_size_limit(settings: SimpleNamespace) -> None:
    with pytest.raises(PayloadTooLargeError):
        validate_upload("big.pdf", 1024 * 1024 + 1, settings=settings, content=b"%PDF-1.4")


def test_validate_upload_rejects_empty(settings: SimpleNamespace) -> None:
    with pytest.raises(UnsupportedFileError):
        validate_upload("empty.pdf", 0, settings=settings, content=b"")


def test_validate_upload_extension_mismatch(settings: SimpleNamespace) -> None:
    with pytest.raises(UnsupportedFileError):
        validate_upload("payload.exe", 100, settings=settings, content=b"MZ\x00\x00")


def test_validate_upload_rejects_fake_pdf(settings: SimpleNamespace) -> None:
    with pytest.raises(UnsupportedFileError):
        validate_upload("fake.pdf", 100, settings=settings, content=b"PK\x03\x04word/document.xml")


def test_validate_upload_rejects_other_office_formats(settings: SimpleNamespace) -> None:
    with pytest.raises(UnsupportedFileError):
        validate_upload(
            "sheet.docx",
            500,
            settings=settings,
            content=b"PK\x03\x04" + b"xl/workbook.xml" + b"x" * 32,
        )


def test_validate_upload_declared_mime_mismatch(settings: SimpleNamespace) -> None:
    with pytest.raises(UnsupportedFileError):
        validate_upload(
            "a.pdf",
            64,
            declared_mime="text/html",
            settings=settings,
            content=b"%PDF-1.7\nhello",
        )


def test_safe_path_join_accepts_contained_paths(tmp_path) -> None:
    target = safe_path_join(tmp_path, "uploads", "file.pdf")
    assert target.parent.name == "uploads"
    assert target.is_relative_to(tmp_path.resolve())


@pytest.mark.parametrize(
    "part",
    ["../secret", "a/../../secret", "/etc/passwd", "C:\\Windows\\system32", "\\\\server\\share"],
)
def test_safe_path_join_rejects_escapes(tmp_path, part: str) -> None:
    with pytest.raises(SecurityError):
        safe_path_join(tmp_path, part)


def test_safe_path_join_rejects_symlink_escape(tmp_path) -> None:
    outside = tmp_path.parent / "outside-dir"
    outside.mkdir(exist_ok=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    with pytest.raises(SecurityError):
        safe_path_join(tmp_path, "link", "secret.txt")


def test_token_bucket_consumes_and_refills_with_fake_clock() -> None:
    now = [0.0]
    bucket = TokenBucket(2, 1.0, clock=lambda: now[0])
    assert bucket.try_acquire(2)
    assert not bucket.try_acquire()
    now[0] = 0.5
    assert not bucket.try_acquire()
    now[0] = 1.0
    assert bucket.try_acquire()
    assert bucket.retry_after_s == pytest.approx(1.0)


def test_token_bucket_retry_after_reports_wait() -> None:
    now = [10.0]
    bucket = TokenBucket(1, 0.5, clock=lambda: now[0])
    assert bucket.try_acquire()
    assert bucket.retry_after_s == pytest.approx(2.0)
    now[0] = 11.0
    assert bucket.retry_after_s == pytest.approx(1.0)


def test_rate_limiter_keys_are_isolated() -> None:
    limiter = RateLimiter(capacity=1, refill_per_sec=0.0)
    assert limiter.check("client-a")
    assert not limiter.check("client-a")
    assert limiter.check("client-b")


def test_rate_limiter_evicts_idle_keys() -> None:
    limiter = RateLimiter(capacity=1, refill_per_sec=0.0, max_keys=2)
    limiter.check("a")
    limiter.check("b")
    limiter.check("c")
    assert limiter.size <= 2


def test_hash_ip_is_stable_and_salt_sensitive() -> None:
    first = hash_ip("203.0.113.9", "pepper")
    assert first == hash_ip("203.0.113.9", "pepper")
    assert first != hash_ip("203.0.113.9", "other-pepper")
    assert first != hash_ip("203.0.113.10", "pepper")
    assert len(first) == 64 and "203.0.113.9" not in first


def test_constant_time_equals_handles_text_and_bytes() -> None:
    assert constant_time_equals("secret", "secret")
    assert constant_time_equals(b"secret", b"secret")
    assert not constant_time_equals("secret", "secreu")


def test_escape_html_and_strip_control_chars() -> None:
    assert escape_html('<img src="x">') == "&lt;img src=&quot;x&quot;&gt;"
    assert strip_control_chars("a\x00b\u200cc\nd") == "abc\nd"
