"""Documentation checks that run with the rest of the test suite."""

from __future__ import annotations

import subprocess
import sys

from mica.paths import REPO_ROOT


def test_markdown_relative_links_resolve() -> None:
    """Every relative Markdown link in the repository points at a real file.

    The same check runs in CI as a separate step; running it here means a
    broken link fails ``pytest`` locally as well.
    """
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_links.py"), "--quiet"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "checked" in completed.stdout


def test_headline_results_document_exists_and_cites_run_ids() -> None:
    results = (REPO_ROOT / "RESULTS.md").read_text(encoding="utf-8")
    assert "run `" in results
    assert "desktop" in results
    assert "simulated-hardware" in results
    # Findings must cite an immutable run id, not just a claim.
    assert results.count("2026") >= 10
