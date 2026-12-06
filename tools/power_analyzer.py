"""Estimate duty-cycle current, energy and battery life.

Thin wrapper around ``mica power``::

    python tools/power_analyzer.py --active-current 25 --sleep-current 0.02 \
        --active-ms 20 --period-ms 1000 --battery-mah 200 --derating 0.85
"""

from __future__ import annotations

import sys

from mica.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["power", *sys.argv[1:]]))
