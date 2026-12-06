"""End-to-end tone classification from raw audio to predicted class.

Pipeline: synthetic tone clip -> windowed FFT -> log band energies ->
standardise on the training split -> nearest class centroid -> accuracy.

The classifier is deliberately simple so the preprocessing and evaluation are
inspectable. It writes ``results.json`` next to itself.

This is a controlled audio-feature pipeline, not a speech or music benchmark.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mica.datasets import make_tone_clips, train_test_split_arrays
from mica.metrics import accuracy, confusion_matrix, macro_f1

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CLASS_NAMES = ["low", "mid", "high"]


def log_band_features(
    clips: np.ndarray,
    *,
    sample_rate_hz: int = 4000,
    n_fft: int = 1024,
    bands: int = 32,
) -> np.ndarray:
    """Windowed magnitude spectrum collapsed into log-spaced-energy bands."""
    window = np.hanning(clips.shape[1]).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(clips * window, n=n_fft, axis=1))
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    in_band = frequencies <= 2000.0
    spectrum = spectrum[:, in_band]
    edges = np.linspace(0, spectrum.shape[1], bands + 1).astype(int)
    band_energy = np.stack(
        [
            spectrum[:, start:stop].mean(axis=1)
            for start, stop in zip(edges[:-1], edges[1:], strict=True)
        ],
        axis=1,
    )
    return np.log1p(band_energy)


def main() -> dict:
    clips, labels = make_tone_clips(60, seed=7)
    features = log_band_features(clips)
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [features, labels], test_fraction=0.25, seed=11
    )

    mean = x_train.mean(axis=0)
    std = np.maximum(x_train.std(axis=0), 1e-6)
    train = (x_train - mean) / std
    test = (x_test - mean) / std

    centroids = np.stack(
        [train[y_train == index].mean(axis=0) for index in range(3)]
    )
    distances = np.linalg.norm(test[:, None, :] - centroids[None, :, :], axis=2)
    predictions = distances.argmin(axis=1)
    matrix = confusion_matrix(predictions, y_test, num_classes=3)

    document = {
        "example": "audio-tone-classification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "measurement_kind": "desktop",
        "data": "synthetic tone clips, 0.25 s at 4 kHz",
        "classes": CLASS_NAMES,
        "clip_samples": int(clips.shape[1]),
        "feature_dim": int(features.shape[1]),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "classifier": "nearest class centroid on standardised log band energies",
        "accuracy": accuracy(predictions, y_test),
        "macro_f1": macro_f1(predictions, y_test, num_classes=3),
        "confusion_matrix": matrix.tolist(),
        "note": (
            "Synthetic tone bursts, not speech. The pipeline demonstrates "
            "windowing, FFT features and evaluation; it is not an audio benchmark."
        ),
    }
    RESULTS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    print("Audio tone classification")
    print(f"  clips:      {len(clips)} ({len(y_train)} train / {len(y_test)} test)")
    print(f"  features:   {document['feature_dim']} log band energies")
    print(f"  accuracy:   {document['accuracy']:.4f}")
    print(f"  macro F1:   {document['macro_f1']:.4f}")
    print("  confusion matrix (rows=true, cols=predicted):")
    for name, row in zip(CLASS_NAMES, matrix):
        print(f"    {name:<10} {row.tolist()}")
    print(f"  result: {RESULTS.relative_to(HERE.parent.parent)}")
    return document


if __name__ == "__main__":
    main()
