# Synthetic Data

Small, deterministic datasets used by experiments that do not need a real
corpus. Generation is seeded and local; nothing is downloaded.

| Generator | Module | Output | Used for |
|---|---|---|---|
| Synthetic images | `mica.datasets.make_synthetic_images` | `(N, 8, 8)` float32, 3 classes | Architecture and compression comparisons |
| Sensor windows | `mica.datasets.make_sensor_windows` | `(N, 64, 3)` float32, normal/anomaly | Streaming, fusion, robustness |
| Tone clips | `mica.datasets.make_tone_clips` | `(N, 1000)` float32, 3 classes | Preprocessing, MFCC, streaming |

## Generate the committed samples

```bash
python shared/synthetic-data/generate_samples.py
```

The script writes to `shared/synthetic-data/samples/` and a `manifest.json`
containing seeds, shapes and SHA-256 digests. It is safe to re-run; output is
deterministic for the same seed and dependency version.

## What these datasets are and are not

They are *controlled probes*. Spatial patterns make it possible to verify that
a convolution learns something and that quantisation preserves it. The sensor
windows contain injected impulses, level shifts and high-frequency bursts so
that detection behaviour is measurable.

They are **not** representative of real audio, images or accelerometer data.
Results on these generators do not establish field accuracy. Domain experiments
state this limitation explicitly.

## Reproducibility

- Generators accept an explicit `seed`.
- Samples are float32 and fit in memory.
- The manifest records the generator version, shape, seed and digest.
- Experiments that consume a sample record its path and digest in the result
  configuration.
