"""Check that every relative Markdown link in the repository resolves.

Offline and dependency-free: it only parses ``.md`` files and tests whether
the linked file or directory exists on disk. External ``http(s)`` links are
listed but never fetched, so the check never needs network access.

Usage::

    python tools/check_links.py            # human-readable report
    python tools/check_links.py --quiet    # only failures
    python tools/check_links.py --list-external
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def markdown_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*.md"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def check_file(path: Path) -> tuple[list[str], list[str]]:
    """Return (missing local targets, external links) for one Markdown file."""
    missing: list[str] = []
    external: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for target in LINK_PATTERN.findall(text):
        if target.startswith(("http://", "https://")):
            external.append(target)
            continue
        if target.startswith(("mailto:", "#")):
            continue
        local = target.split("#", 1)[0]
        if not local:
            continue
        resolved = (path.parent / local).resolve()
        if not resolved.exists():
            missing.append(f"{target}")
    return missing, external


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    parser.add_argument(
        "--list-external",
        action="store_true",
        help="print external links (never fetched)",
    )
    args = parser.parse_args(argv)

    files = markdown_files(REPO_ROOT)
    failures: list[tuple[Path, list[str]]] = []
    external: set[str] = set()
    for path in files:
        missing, outside = check_file(path)
        external.update(outside)
        if missing:
            failures.append((path, missing))

    if args.list_external:
        for target in sorted(external):
            print(f"external: {target}")

    for path, missing in failures:
        for target in missing:
            print(f"{path.relative_to(REPO_ROOT)} -> {target}")

    print(f"checked {len(files)} markdown files, {len(failures)} with broken links")
    if failures:
        return 1
    if not args.quiet:
        print("all relative links resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
