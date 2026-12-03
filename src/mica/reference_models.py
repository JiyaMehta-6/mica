"""Load shared reference models with their manifest metadata."""

from __future__ import annotations

import json
from pathlib import Path

from .nn import Sequential, TinyCNN, TinyDepthwiseCNN, TinyMLP
from .paths import SHARED_DIR

REFERENCE_MODEL_DIR = SHARED_DIR / "reference-models"

_BUILDERS = {
    "TinyCNN": TinyCNN,
    "TinyDepthwiseCNN": TinyDepthwiseCNN,
    "TinyMLP": TinyMLP,
}


def model_manifest() -> dict:
    path = REFERENCE_MODEL_DIR / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"reference model manifest missing at {path}; run "
            "shared/reference-models/train_reference_models.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference_model(name: str = "image-tiny-cnn") -> tuple[Sequential, dict]:
    """Load a reference model and the metadata for its specific entry."""
    manifest = model_manifest()
    if name not in manifest.get("models", {}):
        raise KeyError(f"unknown reference model {name!r}; available: {sorted(manifest['models'])}")
    entry = manifest["models"][name]
    path = REFERENCE_MODEL_DIR / entry["file"]
    if not path.exists():
        raise FileNotFoundError(f"model file missing: {path}")

    with __import__("numpy").load(path, allow_pickle=False) as data:
        architecture = json.loads(str(data["__architecture__"].item()))
    builder = architecture.get("builder")
    if builder not in _BUILDERS:
        raise ValueError(f"unknown model builder {builder!r}")
    model, _, metadata = Sequential.load(path, _BUILDERS[builder](seed=0).layers)
    return model, {**entry, **metadata}


def model_metadata(name: str = "image-tiny-cnn") -> dict:
    manifest = model_manifest()
    return manifest["models"][name]
