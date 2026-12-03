"""Canonical repository paths.

All MICA tooling resolves paths from this module so that experiments work no
matter which directory they are invoked from. Nothing in this project writes
outside :data:`REPO_ROOT`.
"""

from __future__ import annotations

from pathlib import Path

#: Root of the repository (the directory that contains ``pyproject.toml``).
REPO_ROOT = Path(__file__).resolve().parents[2]

DOCS_DIR = REPO_ROOT / "docs"
DOMAINS_DIR = REPO_ROOT
SHARED_DIR = REPO_ROOT / "shared"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
TOOLS_DIR = REPO_ROOT / "tools"
EXAMPLES_DIR = REPO_ROOT / "examples"

SYNTHETIC_DATA_DIR = SHARED_DIR / "synthetic-data"
BENCHMARK_SCHEMA_DIR = SHARED_DIR / "benchmark-schema"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative_to_root(path: Path) -> str:
    """Return a POSIX-style path relative to the repository root.

    Paths outside the repository are returned unchanged so that result files
    never claim a false location.
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
