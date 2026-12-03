"""Generate the small synthetic samples committed under ``samples/``.

Run from the repository root with the project interpreter:

    python shared/synthetic-data/generate_samples.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mica.datasets import make_sensor_windows, make_synthetic_images, make_tone_clips
from mica.paths import SYNTHETIC_DATA_DIR, relative_to_root

SEED = 2026
SAMPLES_DIR = SYNTHETIC_DATA_DIR / "samples"


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    images, image_labels = make_synthetic_images(
        n_per_class=30, image_shape=(8, 8), n_classes=3, seed=SEED
    )
    windows, window_labels = make_sensor_windows(
        n_normal=40, n_anomaly=20, window_size=64, n_channels=3, seed=SEED + 1
    )
    clips, clip_labels = make_tone_clips(
        n_per_class=8, duration_s=0.25, sample_rate_hz=4000, n_classes=3, seed=SEED + 2
    )

    datasets = {
        "synthetic-images": (images, image_labels),
        "sensor-windows": (windows, window_labels),
        "tone-clips": (clips, clip_labels),
    }

    manifest: dict[str, object] = {
        "generator": "shared/synthetic-data/generate_samples.py",
        "mica_seed_base": SEED,
        "note": (
            "Controlled synthetic probes, not representative field data. "
            "See shared/synthetic-data/README.md."
        ),
        "datasets": {},
    }

    for name, (features, labels) in datasets.items():
        path = SAMPLES_DIR / f"{name}.npz"
        np.savez_compressed(path, features=features, labels=labels)
        manifest["datasets"][name] = {
            "path": relative_to_root(path),
            "features_shape": list(features.shape),
            "features_dtype": str(features.dtype),
            "labels_shape": list(labels.shape),
            "class_counts": {
                str(int(label)): int((labels == label).sum())
                for label in np.unique(labels)
            },
            "features_sha256": digest(features),
            "labels_sha256": digest(labels),
        }

    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(datasets)} datasets to {relative_to_root(SAMPLES_DIR)}")
    for name, record in manifest["datasets"].items():
        print(f"  {name}: {record['features_shape']}")


if __name__ == "__main__":
    main()
