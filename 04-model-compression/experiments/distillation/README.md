# Knowledge Distillation into a Compact Student

## Objective

Train a TinyCNN teacher to convergence on the synthetic 8×8 task, freeze it,
and train much smaller MLP students from its soft targets. Each student size
(8 and 4 hidden units) is trained four times from identical initial weights:
once on hard labels only, and once per temperature in T ∈ {1, 2, 4} with a
fixed mixing coefficient α = 0.7. The experiment reports test accuracy for
every variant together with exact parameter and MAC counts, so the accuracy
gain from distillation is always read against the size budget it buys.

## Background

Distillation (Hinton et al., 2015) trains a small *student* to match a large
*teacher*'s output distribution rather than only the one-hot labels. At
temperature `T > 1` the softmax is softened, so the target for an "easy"
example is no longer a hard 1/0 vector: the relative probability the teacher
gives to the wrong classes — the so-called dark knowledge — becomes visible
and can teach the student which mistakes are less serious.

With student logits `z`, teacher logits `z_t`, temperature `T`,
`p = softmax(z / T)` and `q = softmax(z_t / T)`, the loss used here is

```
L = (1 - alpha) * CE(y, softmax(z)) + alpha * T^2 * mean(-sum_c q_c log p_c)
```

The gradient with respect to `z` follows from
`d(-sum_c q_c log p_c)/dz_k = (p_k - q_k) / T` (the `1/T` is the chain rule
through `z / T`, and `sum_c q_c = 1`):

```
dL/dz = (1 - alpha) * (p_hard - y) / n + alpha * T * (p - q) / n
```

The `T^2` factor compensates exactly this `1/T`, so the magnitude of the soft
term stays comparable to the hard-label term as `T` grows instead of vanishing.

Two properties matter for reading the results:

- **Distillation is a training-time technique.** The teacher is needed only
  while fitting the student; inference cost is the student's alone. This is
  different from pruning, which must actually shrink tensors to reduce
  storage or compute.
- **The teacher must already be trained.** Soft targets from an untrained
  teacher transfer noise, not structure. The experiment therefore trains the
  teacher first and aborts if its test accuracy is below 0.95.

`mica.nn.train` only implements hard-label cross-entropy, so the student loop
is written inside the experiment: `model.forward`, `model.backward(grad)`,
`Adam.update(model.parameters, model.gradients)` with deterministic
per-epoch permutations. With `alpha = 0` that loop reduces exactly to
`mica.nn.train` for the same seed, batch size and learning rate, so the
hard-label rows are a true control.

## Method

| Item | Value |
|---|---|
| Teacher | `TinyCNN` (1,299 parameters; 21,619 MACs) |
| Students | `TinyMLP` 8 hidden (547 parameters; 547 MACs) and 4 hidden (275 parameters; 275 MACs) |
| Data | Synthetic 8×8 images, 240 total, deterministic 75/25 split (180 train / 60 test) |
| Training | Adam, 60 epochs, batch 16, lr 0.01 — teacher and every student variant |
| Variants per student | hard labels; distillation at T = 1, 2, 4 |
| Distillation | α = 0.7, teacher logits precomputed once and frozen |
| Seed | 2026 (data, teacher init, student init, batch order) |

Every variant of a given student size starts from the same initial weights,
so rows differ only in the loss. MAC counts use the repository's `macs()`
accounting (multiply-accumulate plus bias additions).

## How to run

```bash
python -m mica run model-compression --experiment distillation
```

Runtime is about 10 seconds on a laptop. Outputs `results/latest.json`,
`results/metrics.csv` and `results/figures/accuracy-vs-temperature.png`.

Note: this run was produced with the option-first order,
`python -m mica run --experiment distillation model-compression`, because the
`run` subparser's `nargs=argparse.REMAINDER` positional used to swallow
`--experiment` when the domain came first. That ordering bug has since been
fixed in `src/mica/cli.py`, so both orders work now; the committed result is
unaffected. `python experiment.py` inside the experiment directory is
equivalent to either.

## Results

Measured 2026-12-14, run `20261214T151109Z-2a2a4aed`, desktop, Python 3.14.7,
NumPy 2.5.5. Teacher test accuracy is 1.000 (60/60).

Size accounting (exact for these shapes):

| Model | Parameters | MACs | Parameter reduction | MAC reduction |
|---|---:|---:|---:|---:|
| Teacher `TinyCNN` | 1,299 | 21,619 | — | — |
| Student, 8 hidden | 547 | 547 | 57.9% | 97.5% |
| Student, 4 hidden | 275 | 275 | 78.8% | 98.7% |

Accuracy per training variant (test split, 60 samples; one sample = 1.67
percentage points):

| Student | Variant | T | α | Test accuracy | Δ vs hard labels | Final train loss |
|---|---|---:|---:|---:|---:|---:|
| 8 hidden | hard labels | — | 0.0 | 0.933 | — | 0.0234 |
| 8 hidden | distilled | 1 | 0.7 | 0.933 | +0.000 | 0.0235 |
| 8 hidden | distilled | 2 | 0.7 | 0.933 | +0.000 | 0.1685 |
| 8 hidden | distilled | 4 | 0.7 | 0.933 | +0.000 | 3.5343 |
| 4 hidden | hard labels | — | 0.0 | 0.800 | — | 0.5128 |
| 4 hidden | distilled | 1 | 0.7 | 0.800 | +0.000 | 0.5130 |
| 4 hidden | distilled | 2 | 0.7 | 0.883 | +0.083 | 0.9265 |
| 4 hidden | distilled | 4 | 0.7 | 0.833 | +0.033 | 5.0875 |

Figure: `results/figures/accuracy-vs-temperature.png` — teacher, hard-label
and distilled accuracy against temperature for both student sizes.

Observations:

- **Distillation helps exactly where the student is capacity-limited.** At 4
  hidden units the hard-label student reaches only 0.800, and T = 2 lifts it
  to 0.883 — five more of the 60 test samples — while T = 4 reaches 0.833 and
  T = 1 changes nothing.
- **At 8 hidden units every variant ties at 0.933.** The student can already
  fit the task, so the soft targets move the training loss (0.0234 → 0.1685 →
  3.5343, the last dominated by the T² scale) without changing a single
  prediction. Distillation is not free accuracy; it trades against capacity
  and against the hard-label signal that `alpha = 0.7` still keeps.
- **T = 1 is effectively a no-op on this task.** The teacher is already
  saturated (training loss 2.2e-05), so its T = 1 targets are nearly one-hot
  and the soft term mostly restates the label. Softening — not merely
  matching the teacher's distribution — is what changes the outcome.
- **The size reduction is real, unlike unstructured pruning.** Both parameter
  and MAC counts fall because the architecture is smaller: 97.5% fewer MACs
  at 8 hidden units and 98.7% at 4, versus a teacher that scores 1.000.
- **The best measured trade-off is the distilled 4-unit student**: 275
  parameters (78.8% fewer) at 0.883, versus 547 parameters (57.9% fewer) at
  0.933 for hard-label training — two different budgets, not one ranking.

## Limitations

- One model family, one synthetic and saturated task, one seed (2026). The
  +8.3 point gain at 4 hidden units is five test samples on a 60-sample
  split; it is indicative, not a statistical claim.
- Only α = 0.7 and T ∈ {1, 2, 4} were swept, with one teacher architecture
  and one teacher budget. Other α values, longer hard-label training and a
  larger teacher were not explored.
- Teacher and student see the same 180 training samples for the same 60
  epochs. Distillation's usual regime — a teacher trained far longer than
  the student's budget — is not measured here.
- Training-time cost is ignored: computing and storing teacher logits adds
  work and memory that inference-side metrics do not show.
- MAC counts are analytical, not measured latency or energy. Whether the
  smaller model is actually faster on a target device is Domain 05/12.
- No claim is made about real image benchmarks or about distillation
  generally improving accuracy; on this task it did so only at the tighter
  capacity point.

## References

1. Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*,
   arXiv:1503.02531, 2015.
2. Buciluǎ, Caruana & Niculescu-Mizil, *Model Compression*, KDD 2006.
3. Romero, Ballas, Ebrahimi, Chassang, Gatta & Bengio, *FitNets: Hints for
   Thin Deep Nets*, arXiv:1412.6550, 2014.
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
