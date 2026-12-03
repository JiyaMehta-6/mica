"""MICA: Microcontroller Intelligence, Computation & Analysis.

MICA is an engineering reference for understanding, optimizing, testing and
deploying machine learning on constrained hardware. The Python package in
``src/mica`` contains the shared experiment infrastructure used by the domain
experiments at the repository root.

Only the standard library is imported eagerly. Scientific dependencies are
imported by the modules that need them so that lightweight tooling (for
example ``mica list``) works in a minimal environment.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
