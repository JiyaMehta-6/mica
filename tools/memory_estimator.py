"""Estimate parameter, activation and arena memory for a model.

Thin wrapper around ``mica estimate``::

    python tools/memory_estimator.py image-tiny-cnn --bits 8
"""

from __future__ import annotations

import sys

from mica.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["estimate", *sys.argv[1:]]))
