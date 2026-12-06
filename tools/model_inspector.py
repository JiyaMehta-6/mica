"""Inspect a MICA ``.npz`` or ONNX model.

This is a thin wrapper around ``mica inspect`` so the tool also works when the
CLI entry point is not on ``PATH``::

    python tools/model_inspector.py shared/reference-models/image-tiny-cnn.npz
"""

from __future__ import annotations

import sys

from mica.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["inspect", *sys.argv[1:]]))
