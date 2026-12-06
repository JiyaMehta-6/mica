"""Regenerate the experiment index and metrics CSV from committed results.

Thin wrapper around ``mica report``::

    python tools/report_generator.py
    python tools/report_generator.py --output benchmarks/reports
"""

from __future__ import annotations

import sys

from mica.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["report", *sys.argv[1:]]))
