# Examples

End-to-end applications that use the shared `mica` package and the committed
reference model. They are small, deterministic and run on a desktop CPU. Each
one documents the pipeline, the measured output and what it does not prove.

| Example | Task | Data | Status |
|---|---|---|---|
| [`image-classification`](image-classification/) | 8×8 pattern classification | Synthetic images | Runnable |
| [`audio-tone-classification`](audio-tone-classification/) | Tone-burst classification | Synthetic audio | Runnable |
| [`sensor-anomaly`](sensor-anomaly/) | Vibration anomaly detection | Synthetic sensor windows | Runnable |

Each example writes a `results.json` next to its script. Re-run the script to
refresh it; the committed copy records the measured output of the last run.

These are pipeline demonstrations on controlled synthetic data. They are not
benchmarks of real vision, speech or machinery, and they are not microcontroller
measurements.
