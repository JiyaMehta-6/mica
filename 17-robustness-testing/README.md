# 17 — Robustness & Distribution Shift

## Scope

Models fail gracefully or catastrophically when inputs change. This domain
measures robustness to Gaussian and impulse noise, missing sensor data,
out-of-distribution inputs, environmental variation and drift, and tracks
confidence degradation.

## Questions

- How much noise can the reference model tolerate before accuracy collapses?
- What happens when one sensor channel is missing or stuck?
- Can a simple score detect out-of-distribution inputs?
- How quickly is drift detected, and at what false-positive cost?
- Does the model fail confidently or with degraded confidence?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `noise-sweep` | Gaussian and impulse noise sweeps; accuracy and confidence curves | Desktop |
| `missing-data` | Drop, freeze or zero channels; degradation and recovery | Desktop |
| `ood-detection` | Energy/softmax/mahalanobis-style scores on synthetic OOD inputs | Desktop |
| `drift-detection` | Windowed feature drift with detection delay and false alarms | Desktop (simulation) |

## Measurement notes

Perturbation magnitude, seed and trial count are recorded. Synthetic OOD data is
not evidence of field robustness. Confidence calibration is reported with the
metric definition, and no threshold is tuned on the evaluation set.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
