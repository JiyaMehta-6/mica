# Silent Corruption under Input, Activation and Parameter Faults

## Objective

Inject realistic single-bit and single-value faults into the reference CNN and
measure two things separately:

- **Does the prediction change?** A fault that changes the output is a
  correctness problem.
- **Is it detected?** A NaN check and a parameter checksum catch some faults and
  miss others. The difference between "was detected" and "was detected *and*
  changed the prediction" is the silent-corruption rate.

## Background

Embedded inference has no error-correcting memory and usually no end-to-end
integrity check. Faults arrive from many directions:

- a sensor returns NaN, or a pixel sticks at its rail;
- a bit flips in an input buffer or an activation tensor;
- a weight stored in flash or loaded into RAM is corrupted.

These have different signatures. NaN is trivially visible. A stuck pixel is
finite and in range, so it is invisible to any plausibility check that only
looks for non-finite values. A float32 bit flip may hit a mantissa bit and
change a value by one part in eight million — harmless — or hit an exponent bit
and produce a huge number or NaN.

A CRC over the parameters catches any changed weight, but only if the check is
run. Turning the check on is a design decision with a boot-time cost (measured
in the recovery-time experiment).

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Evaluation set | 180 synthetic images (60/class), seed 99 |
| Trials per fault type | 80 |
| Input faults | one NaN pixel, one stuck 0/1 pixel, one float32 bit flip per image |
| Activation fault | one float32 bit flip per image in one randomly chosen layer |
| Parameter fault | one float32 bit flip in one random weight/bias |
| Detection | non-finite input/output, plus optional CRC-32 over parameters |
| Seed | 2026 |

Each trial injects a fresh fault into the whole 180-image batch. A trial's
`detected` flag is batch-level: one non-finite input or output marks the trial
detected. The `silent_corruption_rate` is counted per sample and averaged, so a
changed prediction in a detected trial is not counted as silent.

## How to run

```bash
python -m mica run fault-tolerance --experiment fault-injection
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and one grouped bar chart.

## Results

Measured 2026-12-06, run `20261206T143510Z-8c130328`, desktop, Python 3.14.7,
NumPy 2.5.5. Clean accuracy is 100% on the 180 evaluation images.

| Fault | Prediction changed | Detected (trial) | Silent corruption |
|---|---:|---:|---:|
| Input NaN | 0.667 | **1.000** | **0.000** |
| Input stuck pixel | 0.00007 | 0.000 | 0.00007 |
| Input bit flip | 0.0140 | 0.900 | 0.0004 |
| Activation bit flip | 0.0197 | 0.463 | **0.0097** |
| Parameter bit flip, no check | 0.0206 | 0.013 | **0.0122** |
| Parameter bit flip, CRC check | 0.0206 | **1.000** | **0.000** |

| Metric | Value |
|---|---:|
| Silent-corruption reduction from checksum | 0.0122 |
| Clean accuracy | 1.000 |

Observations:

- **NaN is caught but not free.** An input NaN is always detected by the
  non-finite check, yet it changes 66.7% of predictions before that check
  fires. Detection prevents *reporting* a garbage answer; it does not prevent
  the fault from happening.
- **A stuck pixel is invisible.** Replacing one pixel with 0 or 1 is finite and
  in range, so nothing in this pipeline flags it. It changed only 1 prediction
  in 14,400 samples (0.007%), but that one is silent. A range check alone cannot
  find it.
- **Most input bit flips are detected — through the output.** 90% of trials
  produced a non-finite value somewhere in the output, because a bit flip in
  one of 11,520 input elements per trial often hits an exponent. The 10% of
  trials with finite outputs still had a small silent rate (0.04% of samples).
- **Activation bit flips are the worst of the checked faults.** Only 46% of
  trials produced a non-finite output, so more than half went unchecked, and
  silent corruption reached 0.97%. An activation tensor is not covered by the
  parameter checksum, so this is exactly the gap that a per-layer or per-output
  finite check would need to close.
- **The checksum only helps if it is run.** The unchecked and checked parameter
  rows inject the *same* faults and change predictions at the same 2.06% rate.
  Without the check, only the 1.25% of trials whose output went non-finite were
  detected and 1.22% of samples were silently corrupted. With the CRC, every
  changed parameter is detected and silent corruption is exactly zero.
- **Changed ≠ wrong.** Here every change is an error only because clean accuracy
  is 100%. On a harder task some changed argmaxes would still be correct, so the
  true error rate is bounded above by the change rate.

## Limitations

- **Software bit flips, not physical faults.** No radiation, voltage glitch,
  stuck-at memory cell, bus error or ageing. A flipped bit in an `uint32` view of
  a float is a model of a fault, not a hardware experiment.
- One fault per trial. Multiple simultaneous faults, correlated faults and
  permanent faults are not studied.
- Batch-level detection is generous: a single non-finite element flags all 180
  samples in the trial. Per-sample detection would show a higher silent rate.
- The NaN check is the only input-validity check. No range, temporal-consistency
  or distribution check is tested, so the stuck-pixel result says nothing about
  detectors that would catch it.
- CRC-32 is an error-detecting code, not a cryptographic one. It catches random
  bit flips with high probability, not deliberate tampering; Domain 20 covers
  signed update integrity.
- The model is tiny (1,299 parameters) and the task is easy. Bit-flip sensitivity
  does not transfer to larger networks or quantised integer weights.
- 80 trials per fault type; rates near 0.01 have wide sampling error.
- Desktop only.

## References

1. Constantinescu, *Impact of Deep Learning on Nanoscale Reliability*, IEEE
   Design & Test, 2016 (transient faults in neural networks).
2. Reagen et al., *Ares: A Framework for Quantifying the Resilience of Deep
   Neural Networks*, DAC 2018.
3. MICA [`src/mica/faults.py`](../../../src/mica/faults.py) (bit-flip injection,
   CRC-32 checksums and activation faults).
4. MICA [`19-fault-tolerance/experiments/recovery-time`](../recovery-time/)
   (the cost of the integrity check at boot).
