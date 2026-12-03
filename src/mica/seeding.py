"""Deterministic seeding helpers.

MICA experiments must be reproducible. Every experiment calls
:func:`set_seed` before generating data or initialising model parameters.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and hash randomisation and return a NumPy generator.

    ``PYTHONHASHSEED`` only affects child processes that are started after it
    is set. It cannot retroactively change the current interpreter, but setting
    it keeps subprocess-based experiments reproducible.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    return np.random.default_rng(seed)


def describe_seed(seed: int) -> dict[str, int]:
    """Return a JSON-friendly seed record for result metadata."""
    return {"python_random": seed, "numpy": seed % (2**32), "generator": seed}
