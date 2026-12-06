"""End-to-end vibration anomaly detection on synthetic sensor windows.

Pipeline: multi-channel window -> time and frequency features -> diagonal
z-score model fitted on normal training windows -> threshold at the 95th
percentile of normal scores -> TPR, FPR, precision and AUROC on a held-out set.

This is a controlled anomaly-detection pipeline, not a machinery or predictive
maintenance benchmark.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mica.datasets import make_sensor_windows, train_test_split_arrays
from mica.robustness import auroc

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
SAMPLE_RATE_HZ = 100.0


def window_features(windows: np.ndarray) -> np.ndarray:
    """Per-channel time and spectral features for each window."""
    features = []
    frequencies = np.fft.rfftfreq(windows.shape[1], d=1.0 / SAMPLE_RATE_HZ)
    high_band = frequencies > 15.0
    for channel in range(windows.shape[2]):
        signal = windows[:, :, channel]
        rms = np.sqrt(np.mean(signal**2, axis=1))
        mean_abs = np.mean(np.abs(signal), axis=1)
        std = np.std(signal, axis=1)
        peak = np.max(np.abs(signal), axis=1)
        max_step = np.max(np.abs(np.diff(signal, axis=1)), axis=1)
        zero_crossings = np.mean(
            signal[:, 1:] * signal[:, :-1] < 0.0, axis=1
        )
        power = np.abs(np.fft.rfft(signal, axis=1)) ** 2
        high_ratio = power[:, high_band].sum(axis=1) / (
            power.sum(axis=1) + 1e-12
        )
        features.extend(
            [rms, mean_abs, std, peak, max_step, zero_crossings, high_ratio]
        )
    return np.stack(features, axis=1)


def main() -> dict:
    windows, labels = make_sensor_windows(300, 100, seed=13)
    features = window_features(windows)
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [features, labels], test_fraction=0.30, seed=17
    )

    normal_train = x_train[y_train == 0]
    mean = normal_train.mean(axis=0)
    std = np.maximum(normal_train.std(axis=0), 1e-6)

    def score(values: np.ndarray) -> np.ndarray:
        return np.mean(((values - mean) / std) ** 2, axis=1)

    train_scores = score(normal_train)
    threshold = float(np.quantile(train_scores, 0.95))
    test_scores = score(x_test)
    predictions = (test_scores > threshold).astype(np.int64)

    true_positive = int(np.sum((predictions == 1) & (y_test == 1)))
    false_positive = int(np.sum((predictions == 1) & (y_test == 0)))
    false_negative = int(np.sum((predictions == 0) & (y_test == 1)))
    true_negative = int(np.sum((predictions == 0) & (y_test == 0)))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    detection_auroc = auroc(
        test_scores[y_test == 1], test_scores[y_test == 0]
    )

    document = {
        "example": "sensor-anomaly",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "measurement_kind": "desktop",
        "data": "synthetic 3-channel accelerometer-like windows",
        "window_size": int(windows.shape[1]),
        "channels": int(windows.shape[2]),
        "feature_dim": int(features.shape[1]),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "normal_train_samples": int(len(normal_train)),
        "classifier": "diagonal z-score on normal training windows",
        "threshold": threshold,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": false_positive / max(1, false_positive + true_negative),
        "auroc": detection_auroc,
        "note": (
            "Synthetic vibration-like windows, not real machinery data. The "
            "threshold is set on normal training scores only; this is a "
            "pipeline demonstration, not a maintenance benchmark."
        ),
    }
    RESULTS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    print("Sensor anomaly detection")
    print(f"  windows:    {len(windows)} ({len(y_train)} train / {len(y_test)} test)")
    print(f"  features:   {document['feature_dim']} per window")
    print(f"  threshold:  {threshold:.4f} (95th percentile of normal scores)")
    print(f"  precision:  {precision:.4f}")
    print(f"  recall:     {recall:.4f}")
    print(f"  F1:         {f1:.4f}")
    print(f"  FPR:        {document['fpr']:.4f}")
    print(f"  AUROC:      {detection_auroc:.4f}")
    print(f"  result: {RESULTS.relative_to(HERE.parent.parent)}")
    return document


if __name__ == "__main__":
    main()
