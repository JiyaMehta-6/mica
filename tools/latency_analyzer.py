"""Summarise latency samples from a JSON or CSV file.

Thin wrapper around ``mica analyze``::

    python tools/latency_analyzer.py 12-latency-profiling/experiments/steady-state/results/latest.json
"""

from __future__ import annotations

import sys

from mica.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["analyze", *sys.argv[1:]]))
