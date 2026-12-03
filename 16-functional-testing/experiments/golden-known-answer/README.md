# Golden Known-Answer Test

## Objective

Build a golden known-answer test for the reference CNN and verify it end to
end. The test records a deterministic input set, the model's float32 outputs and
provenance metadata, then reloads the committed file and recomputes every value.
A second measurement perturbs one weight by increasing amounts to show how small
a drift the tolerance check can detect, and why a byte digest and a numerical
tolerance answer different questions.

## Background

A golden test fixes an input and its accepted output. It catches silent changes
in weights, preprocessing, layer order, dtypes and kernels that an accuracy
metric can miss, especially when accuracy is already saturated. The golden file
is only useful if it carries enough provenance to know **which** model, dataset,
seed and tolerance produced it; otherwise a stale file becomes an authoritative
wrong answer.

Two checks are common and they are not interchangeable:

- A **byte digest** answers "is this exactly the artifact I recorded?" It is
  strict and cheap, but it fails on harmless last-bit differences.
- A **numerical tolerance** answers "is this close enough for the intended use?"
  It tolerates kernel reordering and different BLAS paths, but it can miss small
  systematic drift below the threshold.

The experiment reports both, plus a deliberate corruption of the stored answer to
confirm the test fails when the golden data itself is wrong.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (committed reference model) |
| Dataset | `mica.datasets.make_synthetic_images`, 8 images per class, 3 classes |
| Samples | 24 |
| Input | `float32`, shape `(24, 1, 8, 8)` |
| Golden fields | inputs, logits, predictions, labels |
| Metadata | model name, model SHA-256, generator, seed, tolerance |
| Tolerance | `atol=1e-6`, `rtol=0` |
| Perturbation | add `delta` to one float32 weight of a model copy |
| Seed | 2026 |

The golden file is written to `results/golden/golden-image-tiny-cnn.npz`. The
experiment then loads it back, recomputes the forward pass and compares arrays,
predictions and the stable array digest.

## How to run

```bash
python -m mica run functional-testing --experiment golden-known-answer
```

Runtime is under a second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/golden/golden-image-tiny-cnn.npz` and
`results/figures/drift-sensitivity.png`.

## Results

Measured 2026-12-03, run `20261203T112458Z-2a577d88`, desktop, Python 3.14.7.

Verification:

| Check | Result |
|---|---|
| Golden samples | 24 |
| Exact float32 logit match | yes |
| Max recompute absolute difference | 0.0 |
| Prediction agreement | 1.000 |
| Array digest match | yes |
| Tolerance check at 1e-6 | pass |
| Tampered golden output detected | yes |

Drift sensitivity, changing one weight:

| Weight delta | Max abs logit change | Changed predictions | Tolerance pass | Digest pass |
|---:|---:|---:|---|---|
| 0 | 0.0 | 0 | yes | yes |
| 1e-8 | 0.0 | 0 | yes | yes |
| 1e-7 | 9.5e-7 | 0 | yes | **no** |
| 1e-6 | 2.9e-6 | 0 | **no** | no |
| 1e-5 | 1.8e-5 | 0 | no | no |
| 1e-4 | 1.7e-4 | 0 | no | no |
| 1e-3 | 1.7e-3 | 0 | no | no |
| 1e-2 | 1.9e-2 | 0 | no | no |

Observations:

- **Recomputation is bit-identical in the same process.** The exact match is not
  a general claim about other kernels; it is evidence that the reference path is
  deterministic under the committed environment.
- **A `1e-8` weight change disappears in float32.** The forward pass produces
  the same bytes, so neither check can detect it. Detection has a representable
  floor.
- **A `1e-7` change is invisible to the tolerance but caught by the digest.**
  The max logit change is 9.5e-7, below the 1e-6 threshold, yet the stored bytes
  differ. This is the classic identity-versus-equivalence distinction.
- **From `1e-6` upward the tolerance check fails.** The smallest detected delta
  is 1e-6 under this tolerance and this weight.
- **No perturbation changed a prediction.** With 24 easy synthetic samples the
  class decisions are robust to weight noise long after the logits have moved.
  Accuracy would have reported "no change" for every row; logits and digests
  did not.
- **The corruption check passes.** Flipping one stored logit by 1e-3 changes the
  digest, so the harness does not silently trust a corrupted golden file.

## Limitations

- **Desktop reference path only.** This is a NumPy forward pass, not a firmware
  or compiled-kernel equivalence test.
- The dataset is small and synthetic; it is a test fixture, not a benchmark.
- One weight was perturbed in one position. Sensitivity depends on the weight,
  its fan-out and the input sample; these deltas are not universal thresholds.
- The digest covers the array bytes, dtype, shape and names, not the metadata
  payload. Metadata is checked separately by the loader.
- A tolerance of `1e-6` is a choice for this float32 path, not a standard for
  quantised or hardware kernels. Those need a documented error budget.
- Same-process determinism does not prove cross-platform determinism; BLAS,
  compiler flags and instruction selection can change summation order.

## References

1. Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and
   Technical Debt Reduction*, IEEE Big Data 2017 (known-answer and golden
   tests).
2. IEEE/ISO/IEC 29119-4, *Software and Systems Engineering — Software Testing —
   Part 4: Test Techniques* (oracle-based testing).
3. MICA [`src/mica/testing.py`](../../../src/mica/testing.py) (golden save/load
   and stable array digests).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
