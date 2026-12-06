# Sensor Anomaly Detection Example

A condition-monitoring pipeline on synthetic three-channel vibration-like
windows. Normal windows fit a diagonal z-score model; anomalous windows should
score above a threshold set only on normal training data.

## Pipeline

```text
make_sensor_windows (64-sample windows, 3 channels, 400 windows)
  -> per-channel time features (RMS, mean abs, std, peak, max step,
     zero-crossing rate)
  -> per-channel high-frequency power ratio
  -> 21 features
  -> fit mean/std on normal training windows only
  -> score = mean squared z-score
  -> threshold = 95th percentile of normal training scores
  -> TPR, FPR, precision, recall, F1, AUROC on held-out data
```

The threshold never sees test labels, so the reported FPR is an out-of-sample
rate rather than a fitted one.

## Run

```bash
python examples/sensor-anomaly/run.py
```

Writes `results.json` next to the script. Runtime is under a second.

## Result

Measured 2026-12-06, desktop, Python 3.14.7.

| Metric | Value |
|---|---:|
| Windows | 400 (280 train / 120 test) |
| Features | 21 |
| Normal training windows | 206 |
| Threshold (95th pct normal) | 1.7739 |
| True / false positives | 26 / 8 |
| False negatives | 0 |
| Precision | 0.7647 |
| Recall | 1.000 |
| F1 | 0.8667 |
| FPR | 0.0851 |
| AUROC | 1.000 |

## What this shows

- A model fitted only on normal data can rank synthetic anomalies perfectly
  (AUROC 1.000) and detect every one at the chosen threshold.
- The precision/FPR trade-off is visible: at a 95th-percentile threshold, 8 of 94
  normal test windows are flagged, so precision is 0.76 even with perfect recall.

## What this does not show

- **AUROC 1.000 is a property of the synthetic generator.** The anomalous class
  is constructed to differ in the extracted features; real machinery drift,
  sensor faults and novel operating conditions are much harder.
- No real accelerometer, no sampling jitter, no calibration, no streaming
  deployment and no drift over time.
- The threshold is not tuned for a target false-alarm budget.
- Desktop only.
