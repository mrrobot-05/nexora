"""Offline environment check for Nexora reviewers.

Run ``python scripts/dev_check.py`` (or ``make doctor``) before anything else.
It prints Python/venv details, installed versions of every dependency declared
in ``pyproject.toml``, data-dir counts, provider availability and the state of
the local embedding-model cache. It never makes a network call and never prints
an API key -- only whether a provider is configured.

``--json`` emits the same information as machine-readable JSON.

Exit status is non-zero only for *hard* failures (missing interpreter, venv,
dependencies or unreadable config/database). A missing embedding model is a
warning: the ``hash`` backend needs no download.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sqlite3
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class Check:
    """One PASS/FAIL row; ``hard`` failures make the script exit non-zero."""

    name: str
    passed: bool
    detail: str
    hard: bool = True

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "hard": self.hard,
            "detail": self.detail,
        }


def _requirement_name(requirement: str) -> str:
    """Return the distribution name from a PEP 508 requirement string."""
    match = _NAME_RE.match(requirement.strip())
    if match is None:
        raise ValueError(f"cannot parse requirement: {requirement!r}")
    return match.group(0)


def _provider_values(settings: Any) -> dict[str, bool]:
    """Map providers to availability, without ever reading out key values."""
    try:
        availability = settings.provider_availability()
        return {str(name): bool(available) for name, available in availability.items()}
    except Exception:  # pragma: no cover - defensive for broken config
        return {}


def _data_counts(data_dir: Path) -> tuple[int, int, str]:
    """Count documents/chunks from SQLite without creating any files."""
    db_path = data_dir / "nexora.db"
    if not db_path.is_file():
        return 0, 0, "no database yet"
    try:
        with sqlite3.connect(str(db_path)) as conn:
            documents = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    except sqlite3.Error as exc:
        return 0, 0, f"unreadable: {exc}"
    return documents, chunks, str(db_path)


def collect() -> dict[str, Any]:
    """Gather all observations. Purely local: no imports that fetch models."""
    checks: list[Check] = []

    version = sys.version_info
    python_version = f"{version.major}.{version.minor}.{version.micro}"
    checks.append(
        Check(
            "python",
            version >= (3, 11),
            f"{python_version} (requires >= 3.11)",
        )
    )

    in_venv = Path(sys.prefix).resolve() != Path(sys.base_prefix).resolve()
    venv_dir = (ROOT / ".venv").is_dir()
    checks.append(
        Check(
            "venv",
            in_venv and venv_dir,
            f".venv directory={'yes' if venv_dir else 'no'}; "
            f"interpreter={'venv' if in_venv else 'system'} ({sys.executable})"
            " [informational: CI installs system-wide with uv]",
            hard=False,
        )
    )

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = list(pyproject["project"]["dependencies"])
    requirements.extend(pyproject["project"]["optional-dependencies"]["dev"])
    packages: list[dict[str, Any]] = []
    for requirement in requirements:
        name = _requirement_name(requirement)
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        packages.append({"name": name, "version": installed, "declared": requirement})
    missing = [item["name"] for item in packages if item["version"] is None]
    checks.append(
        Check(
            "packages",
            not missing,
            f"{len(packages) - len(missing)}/{len(packages)} installed"
            + (f"; missing: {', '.join(missing)}" if missing else ""),
        )
    )

    settings: Any = None
    try:
        from nexora.config import Settings

        settings = Settings()
        checks.append(
            Check(
                "config",
                True,
                f"{len(Settings.model_fields)} settings fields loaded from env/.env",
            )
        )
    except Exception as exc:  # noqa: BLE001 - report the import failure, never hide it
        settings = None
        checks.append(Check("config", False, f"{type(exc).__name__}: {exc}"))

    # Provider names and booleans only. Keys are deliberately never read here.
    providers = _provider_values(settings) if settings is not None else {}
    checks.append(
        Check(
            "providers",
            bool(providers),
            ", ".join(f"{name}={'yes' if value else 'no'}" for name, value in providers.items())
            if providers
            else "could not load provider configuration",
        )
    )

    data_dir = Path(os.getenv("NEXORA_DATA_DIR") or (getattr(settings, "data_dir", ROOT / "data")))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    documents, chunks, data_detail = _data_counts(data_dir)
    checks.append(
        Check(
            "data",
            "unreadable" not in data_detail,
            f"{documents} documents / {chunks} chunks ({data_detail})",
        )
    )

    model_name = str(getattr(settings, "embedding_model", "BAAI/bge-small-en-v1.5"))
    hf_home = Path(os.getenv("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    st_home = Path(
        os.getenv("SENTENCE_TRANSFORMERS_HOME")
        or (Path.home() / ".cache" / "torch" / "sentence_transformers")
    )
    model_slug = "models--" + model_name.replace("/", "--")
    candidates = [hf_home / "hub" / model_slug, st_home / model_name]
    cached_paths = [str(path) for path in candidates if path.is_dir() and any(path.iterdir())]
    model_cache = {
        "cached": bool(cached_paths),
        "model": model_name,
        "paths": [str(path) for path in candidates],
    }
    checks.append(
        Check(
            "embedding_model_cache",
            True,
            ("cached at " + ", ".join(cached_paths))
            if cached_paths
            else (
                "not cached; hash backend needs no download, real model (~128 MB) "
                "downloads on first use"
            ),
            hard=False,
        )
    )

    hard_failures = [check for check in checks if not check.passed and check.hard]
    warnings = [check for check in checks if not check.passed and not check.hard]
    return {
        "ok": not hard_failures,
        "python": python_version,
        "venv": in_venv and venv_dir,
        "checks": [check.as_dict() for check in checks],
        "packages": packages,
        "providers": providers,
        "data": {
            "dir": str(data_dir),
            "documents": documents,
            "chunks": chunks,
            "detail": data_detail,
        },
        "embedding_model_cache": model_cache,
        "hard_failures": [check.name for check in hard_failures],
        "warnings": [check.name for check in warnings],
    }


def _print_table(report: dict[str, Any]) -> None:
    print("Nexora developer check (offline; no keys printed)")
    print("=" * 60)
    print(f"{'CHECK':<22} {'STATUS':<6} DETAIL")
    for check in report["checks"]:
        print(f"{check['name']:<22} {check['status']:<6} {check['detail']}")
        if check["status"] == "FAIL" and not check["hard"]:
            print(f"{'':<22} {'':<6} ^ warning only")

    print("\nRequired packages (versions installed in this interpreter)")
    width = max((len(item["name"]) for item in report["packages"]), default=10)
    for item in report["packages"]:
        version = item["version"] or "MISSING"
        print(f"  {item['name']:<{width}}  {version}")

    print("\nConfigured providers (availability only; keys are never shown)")
    for name, available in report["providers"].items():
        print(f"  {name:<16} {'yes' if available else 'no'}")

    data = report["data"]
    print(f"\nData directory: {data['dir']}")
    print(f"  documents={data['documents']}  chunks={data['chunks']}  ({data['detail']})")

    model = report["embedding_model_cache"]
    state = "cached" if model["cached"] else "not cached"
    print(f"\nEmbedding model {model['model']}: {state}")

    verdict = "PASS" if report["ok"] else "FAIL"
    print(
        f"\nRESULT: {verdict} "
        f"({sum(c['status'] == 'PASS' for c in report['checks'])}/{len(report['checks'])} checks, "
        f"{len(report['warnings'])} warning(s))"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    report = collect()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_table(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
