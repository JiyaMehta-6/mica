"""Load shared reference models with their manifest metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .nn import (
    AudioMFCCMLP,
    Sequential,
    SensorMLP,
    TinyCNN,
    TinyDepthwiseCNN,
    TinyMLP,
)
from .paths import SHARED_DIR

REFERENCE_MODEL_DIR = SHARED_DIR / "reference-models"

_BUILDERS = {
    "TinyCNN": TinyCNN,
    "TinyDepthwiseCNN": TinyDepthwiseCNN,
    "TinyMLP": TinyMLP,
    "SensorMLP": SensorMLP,
    "AudioMFCCMLP": AudioMFCCMLP,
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

    model, _, metadata = load_model_file(path)
    return model, {**entry, **metadata}


def load_model_file(path: str | Path) -> tuple[Sequential, dict, dict]:
    """Load any MICA ``.npz`` model using the builder named in its header."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "__architecture__" not in data:
            raise ValueError(f"not a MICA model file: {path}")
        architecture = json.loads(str(data["__architecture__"].item()))
    builder = architecture.get("builder")
    if builder not in _BUILDERS:
        raise ValueError(f"unknown model builder {builder!r} in {path}")
    return Sequential.load(path, _BUILDERS[builder](seed=0).layers)


def model_metadata(name: str = "image-tiny-cnn") -> dict:
    manifest = model_manifest()
    return manifest["models"][name]
