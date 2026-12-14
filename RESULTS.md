# Measured Results — Headline Findings

A short, curated tour of what the committed experiments actually measured.
Every number comes from a committed `results/latest.json`; the run id in each
entry is the immutable copy in that experiment's `results/runs/` directory.
The full index of all experiments, runs and metrics is
[`benchmarks/reports/experiment-index.md`](benchmarks/reports/experiment-index.md);
regenerate it with `python -m mica report`.

**Measurement classes** (see the [README](README.md#measurement-policy)):

| Label | Meaning |
|---|---|
| `desktop` | Host CPU. Supports algorithmic and numerical comparisons only. |
| `simulated-hardware` | Explicit target model (clock, memory, energy). Not silicon. |
| `hardware` | Physical board with recorded provenance. **None published yet.** |

No number below is a microcontroller measurement.

## Quantisation & compression

1. **INT8 post-training quantisation holds accuracy; per-channel scales cut
   logit error.** FP32 accuracy 1.000, INT8 (weights + activations)
   per-channel accuracy 1.000 with logit MAE 0.0592 versus 0.0947 for
   per-tensor scales. INT4 still classifies correctly but logit MAE rises to
   0.437 — the margin, not the label, is what degrades first.
   `desktop` · `03-quantization/experiments/int8-ptq` · run
   `20261203T110724Z-241ebf90`

2. **QAT helps most where PTQ hurts most, and "aggressive" is not better.**
   W8: PTQ logit MAE 0.0601 → QAT (conservative schedule) 0.0555. W4: PTQ
   0.437 → QAT (moderate) 0.319, a 27% reduction, mean of 3 seeds. Accuracy
   stayed 1.000 throughout; the aggressive schedule was the *worst* of the
   three at W8 (0.133). `desktop` · `03-quantization/experiments/qat-finetuning`
   · run `20261207T110218Z-b76416eb`

3. **Distillation pays off only when the student is capacity-starved.** A
   547-parameter student (57.9% fewer parameters, 97.5% fewer MACs than the
   1,299-parameter teacher) scored 0.933 with hard labels and 0.933 distilled
   at every temperature — no gain. The 275-parameter student improved from
   0.800 to 0.883 with T=2 (+8.3 points). `desktop` ·
   `04-model-compression/experiments/distillation` · run
   `20261214T151109Z-2a2a4aed`

4. **Sparsity is recoverable; the sparse *format* is the constraint.** Global
   90% magnitude pruning drops accuracy 1.000 → 0.700 zero-shot and recovers
   to 0.983 after masked fine-tuning; per-layer pruning at the same sparsity
   only reaches 0.717. The 8-bit-value + 32-bit-index sparse format only beats
   dense int8 storage above ~80% sparsity — exactly where accuracy starts to
   need fine-tuning. `desktop` · `04-model-compression/experiments/magnitude-pruning`
   · run `20261203T111054Z-7ebc9f22`

## Robustness

5. **Adversarial fine-tuning works at its training ε and stops there.** PGD
   accuracy at ε=0.20: 0.533 → 0.994 (+46.1 points) with zero clean-accuracy
   cost (1.000 both). At ε=0.32 the same model is *worse* than the standard
   one (0.172 vs 0.217). Random-sign perturbations at ε=0.32 leave 0.967
   accuracy, so most of the damage comes from the sign choice, not the
   magnitude. `desktop` · `17-robustness-testing/experiments/adversarial-attacks`
   · run `20261207T111404Z-295d7ac8`

## Memory

6. **Whether a model fits is an architecture question, not a task question.**
   Under a 2,048-byte combined budget the int8 CNN needs 1,299 bytes of
   parameters plus 640 bytes of peak activation = 1,939 bytes (fits), while
   the int8 MLP's parameters alone are 2,179 bytes (does not). The depthwise
   CNN is the cheapest of the three at 1,571 bytes but has the largest fp32
   activation peak (4,608 bytes). `desktop` (estimates) ·
   `06-memory-management/experiments/peak-activation` · run
   `20261203T111723Z-7d8d62a7`

7. **Peak live bytes understate the arena you actually need.** The trace peaks
   at 1,816 live bytes, yet first-fit needs 2,304 bytes of capacity for zero
   failures (+27%); an adversarial allocation order makes first-fit fail once
   at a capacity where best-fit succeeds. `desktop` (simulation) ·
   `06-memory-management/experiments/fragmentation` · run
   `20261203T111652Z-f802e0df`

## Latency & measurement method

8. **Tails are 2× the median, and cold start is 1.3× warm.** CNN p50 0.192 ms,
   p99 0.395 ms (p99/p50 = 2.06); MLP p50 0.0096 ms — 19.9× faster than the
   CNN on the same host. Median cold/warm ratio 1.33 (max 2.78 on the first
   trial). `desktop` · `12-latency-profiling/experiments/steady-state` run
   `20261203T112042Z-348a9d88`, `cold-vs-warm` run `20261203T112047Z-7d1f9e9c`

   ![Latency percentiles by model](12-latency-profiling/experiments/steady-state/results/figures/latency-percentiles.png)

9. **Sub-millisecond "improvements" need a sample-count argument.** The p99
   confidence interval shrinks from 10.6% of the estimate at the smallest
   sample count to 2.9% at 2,000 samples; detecting a 0.05 ms effect at p50
   needs ≈296 samples per group. A paired p50 difference of 0.0027 ms had a
   confidence interval containing zero — reported as "not distinguishable",
   not as a win. Training-seed accuracy spread (0.9917 ± 0.0091 over 6 seeds)
   is smaller than the binomial standard error (0.0117), so seed noise would
   not be visible in a single run. `desktop` ·
   `12-latency-profiling/experiments/measurement-variance` · run
   `20261207T110553Z-8acaf6b1`

## Energy & end-to-end

10. **Duty cycle, not inference, decides battery life.** 0.761 mJ per
    inference at 18.2 ms active time; sampling once per second averages
    0.236 mA and lasts 721 h on a 200 mAh cell at the configured derating.
    `simulated-hardware` · `13-power-profiling/experiments/duty-cycle` · run
    `20261207T110915Z-f280b3ae`

11. **A full streaming pipeline cannot meet a 100 ms period on the reference
    target; a single-frame policy can.** At 16 MHz and 30 cycles/MAC the full
    pipeline needs a ≥243.9 ms period (adaptive: 186.6 ms; single-frame:
    61.1 ms). Simulated deadline misses at 100 ms: full 1.00, adaptive 1.00,
    single-frame 0.00, always-on rule 0.00. Desktop measurement of the same
    pipeline: p50 0.825 ms, p99 1.63 ms, 27.3% stream drop rate, 31.3% fallback
    rate. `desktop` + `estimated`/`simulated` ·
    `10-streaming-inference/experiments/end-to-end-budget` · run
    `20261207T111158Z-00e40cdd`

    ![Simulated deadline misses by policy](10-streaming-inference/experiments/end-to-end-budget/results/figures/simulated-deadline-miss.png)

## Shared models

12. **The shared reference models are small enough to argue about.**
    `image-tiny-cnn`: 1,299 parameters / 21,619 MACs, 1.000 accuracy on its
    synthetic task. `sensor-mlp`: 338 parameters / 338 MACs, 0.995 on balanced
    normal-vs-anomaly windows. `audio-mfcc-mlp`: 8,067 parameters / 8,067
    MACs, 1.000 on 3-class synthetic tone clips. Digests are pinned in
    [`shared/reference-models/manifest.json`](shared/reference-models/manifest.json).
    `desktop` · see [`shared/reference-models/README.md`](shared/reference-models/README.md)

## Reproducing any of this

```bash
python -m mica verify                 # every committed result is complete and self-consistent
python -m mica benchmark              # one table of all experiments, kinds and run ids
python -m mica run quantization --experiment int8-ptq   # re-run one experiment
python -m pytest                      # full test suite
```
