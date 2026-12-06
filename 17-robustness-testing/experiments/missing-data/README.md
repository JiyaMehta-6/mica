# Accuracy under Missing Pixels, Rows and Blocks

## Objective

Measure how a classifier copes when parts of its input are missing, and whether
a simple fill strategy changes the outcome. Three corruption patterns and two
fills are compared on the same held-out images.

## Background

Missing data is not the same as noise. Noise adds uncertainty around a value;
missing data removes the value entirely. The cheapest response is zero fill,
which invents a black pixel. A slightly more expensive response is mean fill,
which replaces the missing region with the observed mean of that sample and
preserves its DC level.

The pattern also matters. Losing 10% of pixels at random leaves most of the
image intact; losing a 3×3 block removes a contiguous region and can destroy a
local feature.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Evaluation set | 450 synthetic images (150/class), seed 99 |
| Corruption modes | random pixels, whole rows, square block |
| Fill strategies | zero, observed per-sample mean |
| Requested fractions | 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |
| Configurations | 3 modes × 2 fills × 10 fractions = 60 |
| Seed | 2026 |

`pixels` removes each element independently with the requested probability.
`rows` removes `round(fraction × 8)` whole rows per sample. `block` removes a
square of side `round(sqrt(fraction) × 8)`. Because rows and blocks are whole
units, the actual missing fraction can differ from the request; every row
reports `actual_fraction`.

## How to run

```bash
python -m mica run robustness-testing --experiment missing-data
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and one figure with six curves.

## Results

Measured 2026-12-06, run `20261206T142948Z-9deed0f4`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Requested | Pixels zero | Pixels mean | Rows zero | Rows mean | Block zero | Block mean |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.1 | 0.953 | 0.998 | 0.922 | 0.984 | 0.831 | 0.989 |
| 0.3 | 0.649 | 0.976 | 0.736 | 0.984 | 0.562 | 0.898 |
| 0.5 | 0.380 | 0.771 | 0.524 | 0.824 | 0.333 | 0.380 |
| 0.7 | 0.336 | 0.533 | 0.427 | 0.582 | 0.333 | 0.291 |
| 0.9 | 0.333 | 0.416 | 0.369 | 0.402 | 0.333 | 0.333 |

Actual fractions at the displayed rows: block 0.1 removes 14.1%, block 0.3
removes 25.0%, block 0.5 removes 56.3%, block 0.9 removes 100%; rows 0.1 removes
12.5% and rows 0.3 removes 25.0% because rows are removed whole.

| Metric | Value |
|---|---:|
| Clean accuracy | 1.000 |
| Pixels, 10%: zero / mean | 0.953 / 0.998 |
| Pixels, 50%: zero / mean | 0.380 / **0.771** |
| Rows, 50%: zero / mean | 0.524 / **0.824** |
| Block, 10%: zero / mean | 0.831 / **0.989** |
| Mean-fill gain, pixels at 50% | +0.391 |
| Mean-fill gain, rows at 50% | +0.300 |
| Mean-fill gain, block at 10% | +0.158 |
| Max fraction above 90%, pixels mean | 0.4 |
| Max fraction above 90%, rows mean | 0.4 |
| Max fraction above 90%, block mean | 0.1 |

Observations:

- **Mean fill wins everywhere it has information.** At 50% random missing it
  raises accuracy from 38.0% to **77.1%**, a 39.1-point gain; for whole rows at
  50% it raises 52.4% to 82.4%. Zero fill injects a black region that the model
  reads as a pattern, not as "unknown".
- **Zero fill is not harmless.** At 50% pixels it is barely above the 33.3%
  chance rate. Even 10% random zero filling costs 4.7 points, while mean fill
  loses only 0.2.
- **Pattern matters more than raw fraction.** A 14.1% block with zero fill
  scores 83.1%, while 10% random pixels score 95.3%. Contiguous loss destroys a
  local feature; scattered loss leaves the rest of the pattern available.
- **Mean fill extends the useful range to about 40%.** Pixels and rows with
  mean fill stay above 90% accuracy through 40% missing. A block is harsher:
  mean fill stays above 90% only through the 14.1% block at requested 0.1.
- **All curves collapse to the majority class at high fractions.** With three
  balanced classes the floor is 33.3%. At 80–90% zero-filled pixels, accuracy is
  exactly 33.3% and mean confidence is **99.99%** — the model is certain about a
  class it cannot possibly know.
- **Confidence is not a missing-data detector.** Mean fill keeps confidence
  lower at high fractions (about 0.95–0.97) but still far above accuracy. A
  deployment that accepts on confidence would accept degenerate inputs.
- **The mean is a per-sample statistic.** It needs the whole input before it can
  fill, so it cannot be used on a stream before the frame is complete. It also
  assumes missing values are missing at random, which a dead pixel region may
  violate.

## Limitations

- **Synthetic missingness, not sensor faults.** A real dead pixel is stuck at a
  value, a broken row may repeat or float, and a blocked lens may blur rather
  than zero. None of those are modelled.
- Masks are independent of image content, so missingness is not correlated with
  the class or with brightness.
- Mean fill uses the observed mean of the same sample, including any noise. It
  is not an inpainting method and does not use spatial structure.
- Only two fills. No median, nearest-neighbour, interpolation, masked
  convolution or learned imputation.
- One 8×8 input and one tiny model; an 8×8 block is the entire image, so the
  block curves are coarse near the top of the sweep.
- The requested and actual fractions differ for rows and blocks; comparisons
  should use `actual_fraction`, not the requested column.
- Accuracy is against clean-image labels and no confidence calibration is
  applied.
- Desktop only.

## References

1. Little and Rubin, *Statistical Analysis with Missing Data*, 3rd edition,
   Wiley, 2019 (missing-data mechanisms).
2. Hendrycks and Dietterich, *Benchmarking Neural Network Robustness to Common
   Corruptions and Perturbations*, ICLR 2019.
3. MICA [`src/mica/robustness.py`](../../../src/mica/robustness.py)
   (deterministic masks and fill strategies).
4. MICA [`17-robustness-testing/experiments/noise-sweep`](../noise-sweep/)
   (additive noise instead of removal).
