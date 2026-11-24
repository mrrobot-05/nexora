"""Security helpers for untrusted input handling.

Contract:
    * sanitize_filename(name) -> str: strip path separators and control chars.
    * validate_upload(filename, size_bytes, allowed_extensions, max_bytes):
      enforce extension allow-list and size caps; raise core.errors exceptions.
    * detect_prompt_injection(text) -> float: score likelihood that document
      text contains instructions aimed at hijacking the model.
    * Secrets must never be logged; read them from Settings only.

No logic yet — see docs/ARCHITECTURE.md "Security model".
"""
# TODO(stage-7): implement upload validation, path sanitization and injection scoring.
