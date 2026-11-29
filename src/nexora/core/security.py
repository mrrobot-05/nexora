"""Security helpers for untrusted filenames, uploads, paths and identifiers.

All functions are defensive and independent of the API layer. Expected
failures use the shared taxonomy in :mod:`nexora.core.errors` so the API maps
them to 413/415/400 automatically.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from nexora.core.errors import PayloadTooLargeError, SecurityError, UnsupportedFileError

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile(
    r"[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e"
    r"\u2060-\u206f\ufeff]"
)
_BAD_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*]')
_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_DOTS_DASHES_RE = re.compile(r"^[.\-]+")
_ABSOLUTE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|//)")

_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{digit}" for digit in range(1, 10)}
    | {f"LPT{digit}" for digit in range(1, 10)}
)
MAX_FILENAME_CHARS = 120

_MIME_BY_EXTENSION = {
    ".pdf": "application/pdf",
    ".docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
}


@dataclass(frozen=True)
class ValidatedUpload:
    """Safe metadata returned by :func:`validate_upload`."""

    filename: str
    size_bytes: int
    extension: str
    mime: str


def strip_control_chars(text: str, *, keep_newlines: bool = True) -> str:
    """Remove C0/C1 controls (and zero-width characters) from *text*.

    Newlines and tabs are preserved by default so evidence remains readable.
    """
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    if keep_newlines:
        return "".join(
            char for char in cleaned if char in "\n\t" or not _CONTROL_CHARS_RE.match(char)
        )
    return _CONTROL_CHARS_RE.sub("", cleaned)


def escape_html(text: str) -> str:
    """HTML-escape *text* (including quotes) before UI rendering."""
    return html.escape(text, quote=True)


def sanitize_filename(name: str) -> str:
    """Return a safe basename suitable for storage and display.

    Strips both slash styles, controls, zero-width characters and Windows-
    forbidden characters; removes leading dots/dashes; collapses whitespace to
    underscores; caps the name at 120 characters while retaining the extension;
    and defangs reserved DOS device names. ``document`` is the fallback when
    nothing printable remains.
    """
    base = str(name).replace("\\", "/").split("/")[-1]
    cleaned = strip_control_chars(base, keep_newlines=False)
    cleaned = _BAD_FILENAME_CHARS_RE.sub("", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _LEADING_DOTS_DASHES_RE.sub("", cleaned).strip()
    cleaned = _WHITESPACE_RE.sub("_", cleaned)

    suffix = ""
    if "." in cleaned:
        candidate = cleaned[cleaned.rfind(".") :]
        if 1 < len(candidate) <= 12 and candidate[1:].isalnum():
            suffix = candidate
            cleaned = cleaned[: -len(suffix)]
    stem = cleaned[: max(1, MAX_FILENAME_CHARS - len(suffix))]
    result = f"{stem}{suffix}"

    stem_only = (stem or result).split(".")[0].upper()
    if stem_only in _RESERVED_NAMES:
        result = f"_{result}"
    if not result.strip("._-"):
        return "document"
    return result[:MAX_FILENAME_CHARS]


def _settings_or_default(settings: Any | None) -> Any:
    if settings is not None:
        return settings
    # Imported lazily to keep the ``config -> core`` dependency direction.
    from nexora.config import get_settings

    return get_settings()


def _sniff_extension(extension: str, head: bytes) -> None:
    """Raise :class:`UnsupportedFileError` when *head* contradicts *extension*.

    When no bytes are available the structural checks (extension/size) still
    apply; content sniffing is skipped rather than guessed.
    """
    if not head:
        return
    prefix = head.lstrip()[:8]

    if extension == ".pdf":
        if not prefix.startswith(b"%PDF-"):
            raise UnsupportedFileError(
                "file content is not a PDF",
                details={"extension": extension, "magic": repr(prefix[:8])},
            )
        return

    if extension == ".docx":
        if not head.startswith(b"PK\x03\x04"):
            raise UnsupportedFileError(
                "DOCX files must be ZIP archives", details={"extension": extension}
            )
        window = head[:4096]
        if b"word/" in window:
            return
        if b"xl/" in window or b"ppt/" in window:
            raise UnsupportedFileError(
                "Excel and PowerPoint archives are not supported; DOCX only",
                details={"extension": extension},
            )
        raise UnsupportedFileError(
            "ZIP archive does not contain a Word document",
            details={"extension": extension},
        )

    if extension in {".txt", ".md"}:
        if prefix.startswith((b"%PDF-", b"PK\x03\x04")) or b"\x00" in head[:512]:
            raise UnsupportedFileError(
                "file is binary, not plain text", details={"extension": extension}
            )
        sample = head[:4096]
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsupportedFileError(
                "plain-text file is not valid UTF-8", details={"extension": extension}
            ) from exc
        return

    if extension in {".html", ".htm"}:
        lowered = head[:4096].lower()
        if b"<!doctype" not in lowered and b"<html" not in lowered:
            raise UnsupportedFileError("file content is not HTML", details={"extension": extension})
        return

    # Reject other ZIP-based Office formats even if the name was misleading.
    if head.startswith(b"PK\x03\x04"):
        raise UnsupportedFileError(
            "ZIP archives other than DOCX are not supported",
            details={"extension": extension},
        )


def validate_upload(
    filename: str | Path,
    size_bytes: int,
    declared_mime: str | None = None,
    settings: Any | None = None,
    *,
    content: bytes | None = None,
) -> ValidatedUpload:
    """Validate an upload's name, size, extension and (when available) content.

    ``content`` may be supplied directly (e.g. from ``UploadFile.read()``); if
    omitted and *filename* is an existing readable file, its first 4 KB are
    sniffed from disk. Magic-byte mismatches and non-DOCX Office archives are
    rejected with :class:`UnsupportedFileError`; oversize payloads raise
    :class:`PayloadTooLargeError`.
    """
    cfg = _settings_or_default(settings)
    safe_name = sanitize_filename(str(filename))
    extension = Path(safe_name).suffix.lower()

    allowed = {str(item).lower() for item in getattr(cfg, "allowed_extensions", [])}
    if extension not in allowed:
        raise UnsupportedFileError(
            f"unsupported file extension: {extension or '(none)'}",
            details={"extension": extension, "filename": safe_name},
        )

    size_bytes = int(size_bytes)
    if size_bytes <= 0:
        raise UnsupportedFileError(
            "empty files cannot be ingested", details={"filename": safe_name}
        )
    limit_mb = int(getattr(cfg, "max_upload_mb", 25))
    if size_bytes > limit_mb * 1024 * 1024:
        raise PayloadTooLargeError(
            "file exceeds the configured upload size limit",
            details={"size_bytes": size_bytes, "limit_mb": limit_mb},
        )

    head = content[:4096] if content is not None else b""
    if content is None:
        candidate = Path(filename)
        try:
            if candidate.is_file():
                with candidate.open("rb") as handle:
                    head = handle.read(4096)
        except OSError:
            head = b""
    _sniff_extension(extension, head)

    expected_mime = _MIME_BY_EXTENSION.get(extension)
    if declared_mime and expected_mime:
        declared = declared_mime.split(";", 1)[0].strip().lower()
        acceptable = {expected_mime}
        if extension == ".md":
            acceptable.add("text/plain")
        if declared not in acceptable:
            raise UnsupportedFileError(
                f"declared content type {declared!r} does not match {extension}",
                details={"declared_mime": declared_mime, "expected": expected_mime},
            )

    return ValidatedUpload(
        filename=safe_name,
        size_bytes=size_bytes,
        extension=extension,
        mime=expected_mime or "application/octet-stream",
    )


def safe_path_join(base: Path, *parts: str | Path) -> Path:
    """Join *parts* under *base*, rejecting traversal and absolute paths.

    Symlinks are resolved before the containment check, so a link pointing
    outside the base directory is rejected as well. Windows drive-letter and
    UNC forms are rejected even when running on POSIX, as are Windows reserved
    device names (``CON``, ``NUL``, ``COM1`` ...), matched case-insensitively on
    each component's basename without its extension. Backslash separators are
    normalised before the check, so Windows-style traversal is rejected on POSIX
    too.
    """
    root = Path(base).resolve()
    for part in parts:
        text = os.fspath(part)
        if not text or "\x00" in text:
            raise SecurityError("invalid path component", details={"part": text})
        path_part = Path(text)
        # Backslashes are ordinary filename characters on POSIX, so a
        # Windows-style ``..\..\x`` would otherwise look like a single safe
        # component. Normalise before checking so the policy is identical on
        # every platform.
        normalised = PurePosixPath(text.replace("\\", "/"))
        if (
            path_part.is_absolute()
            or path_part.anchor
            or normalised.is_absolute()
            or normalised.anchor
            or _ABSOLUTE_RE.match(text)
            or ".." in path_part.parts
            or ".." in normalised.parts
        ):
            raise SecurityError(
                "absolute paths and parent traversal are not permitted",
                details={"part": text},
            )
        # Windows treats these names as devices even with an extension, so a
        # file named ``nul.txt`` can never be safely created on such a host.
        stem = path_part.name.split(".", 1)[0].upper()
        if stem in _RESERVED_NAMES:
            raise SecurityError(
                "Windows reserved device names are not permitted",
                details={"part": text},
            )
    candidate = root.joinpath(*parts).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise SecurityError(
            "resolved path escapes the permitted base directory",
            details={"base": str(root), "candidate": str(candidate)},
        )
    return candidate


class TokenBucket:
    """Thread-safe token bucket with an injectable monotonic clock."""

    def __init__(
        self,
        capacity: float,
        refill_per_sec: float,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = float(capacity)
        self.refill_per_sec = max(0.0, float(refill_per_sec))
        self._clock = clock or time.monotonic
        self._tokens = float(capacity)
        self._last = self._clock()
        self._lock = threading.RLock()

    def _refill_locked(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_sec)

    def try_acquire(self, n: int = 1) -> bool:
        """Consume *n* tokens if available; never blocks."""
        if n < 0:
            raise ValueError("n must be non-negative")
        with self._lock:
            self._refill_locked()
            if n <= self._tokens:
                self._tokens -= n
                return True
            return False

    @property
    def retry_after_s(self) -> float:
        """Seconds until one more token becomes available (``inf`` if never)."""
        with self._lock:
            self._refill_locked()
            if self.refill_per_sec <= 0:
                return float("inf")
            if self._tokens >= 1.0:
                return 0.0
            return (1.0 - self._tokens) / self.refill_per_sec

    @property
    def available(self) -> float:
        """Current token count (primarily for diagnostics/tests)."""
        with self._lock:
            self._refill_locked()
            return self._tokens


class RateLimiter:
    """Per-key token buckets with lazy eviction of idle keys.

    A single lock protects the key table; each bucket has its own lock, so a
    slow caller never blocks unrelated keys. ``max_keys`` bounds memory; when
    the cap is reached the least recently used buckets are discarded on the
    next access (no background thread required).
    """

    def __init__(
        self,
        capacity: float = 10,
        refill_per_sec: float = 0.5,
        *,
        clock: Callable[[], float] | None = None,
        max_keys: int = 10_000,
        idle_timeout_s: float = 3600,
    ) -> None:
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self._clock = clock or time.monotonic
        self.max_keys = max(1, int(max_keys))
        self.idle_timeout_s = float(idle_timeout_s)
        self._buckets: OrderedDict[str, tuple[TokenBucket, float]] = OrderedDict()
        self._lock = threading.RLock()

    def _evict_locked(self) -> None:
        now = self._clock()
        for key, (_, last_seen) in list(self._buckets.items()):
            if now - last_seen > self.idle_timeout_s:
                del self._buckets[key]
        while len(self._buckets) >= self.max_keys:
            self._buckets.popitem(last=False)

    def check(self, key: str) -> bool:
        """Allow or deny one request for *key*."""
        with self._lock:
            if key not in self._buckets:
                self._evict_locked()
                self._buckets[key] = (
                    TokenBucket(self.capacity, self.refill_per_sec, clock=self._clock),
                    self._clock(),
                )
            bucket, _ = self._buckets[key]
            self._buckets[key] = (bucket, self._clock())
            self._buckets.move_to_end(key)
            return bucket.try_acquire()

    @property
    def size(self) -> int:
        """Number of keys currently tracked."""
        with self._lock:
            return len(self._buckets)


def constant_time_equals(a: str | bytes, b: str | bytes) -> bool:
    """Compare secrets without leaking their contents through timing."""
    left = a.encode("utf-8") if isinstance(a, str) else a
    right = b.encode("utf-8") if isinstance(b, str) else b
    return hmac.compare_digest(left, right)


def hash_ip(ip: str, salt: str) -> str:
    """Return a keyed, stable hash for an IP so raw addresses are never logged."""
    digest = hmac.new(salt.encode("utf-8"), ip.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest


__all__ = [
    "MAX_FILENAME_CHARS",
    "RateLimiter",
    "TokenBucket",
    "ValidatedUpload",
    "constant_time_equals",
    "escape_html",
    "hash_ip",
    "safe_path_join",
    "sanitize_filename",
    "strip_control_chars",
    "validate_upload",
]
