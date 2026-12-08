# Gradient-Based Adversarial Attacks and FGSM Fine-Tuning

## Objective

Measure how much input perturbation is needed to flip the reference CNN's
prediction, then test whether cheap adversarial fine-tuning actually removes
that sensitivity or only masks the gradient. Three attacks at nine perturbation
budgets, two models, and a transferred-attack control.

## Background

An L∞ adversarial example adds a small vector bounded by `epsilon` in every
input coordinate. FGSM uses one step along the sign of the loss gradient:

```text
x_adv = clip(x + epsilon · sign(∇_x loss(f(x), y)))
```

PGD repeats projected ascent for several steps and is a much stronger
first-order attack. A random-sign perturbation with the same radius but no
gradient is the control: if random noise is nearly harmless while FGSM is
destructive, the gradient is carrying real information about the decision
boundary.

Adversarial training adds perturbed examples to the loss. A model can appear
robust because its gradient has become useless (gradient masking) rather than
because the decision boundary has moved. Transferring perturbations from the
standard model to the robust model tests that: if transferred examples still
flip predictions, the robust model's gradient is not simply broken.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Data | 240 synthetic 8×8 images, 75/25 split, seed 2026, noise 0.15 |
| Evaluation | 60 held-out samples |
| Epsilons | 0, 0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.32 (fraction of input range) |
| FGSM | One sign step, clipped to the valid input range |
| PGD | 10 steps, step size `2.5 · epsilon / steps`, seeded random start |
| Random-sign control | Same L∞ radius, no gradient |
| Robust model | FGSM fine-tuning at epsilon 0.20, 20 epochs, lr 0.005, 3 seeds |
| Transfer | Standard-model FGSM examples evaluated on the robust model |
| Measurement | desktop |

All perturbations are clipped to `[0, 1]`. The robust model is the mean over
three fine-tuning seeds; the standard-model rows use seed 2026.

## How to run

```bash
python -m mica run robustness-testing --experiment adversarial-attacks
```

Runtime is about 15 seconds on the desktop host. Outputs `results/latest.json`,
`results/metrics.csv`, `results/runs/<run-id>.json` and four figures.

## Results

Measured 2026-12-07, run `20261207T111404Z-295d7ac8`, desktop, Python 3.14.7,
NumPy 2.5.5. Clean accuracy is 1.000 for both models.

### PGD accuracy across the sweep

| Epsilon | Standard | Robust | Standard ASR | Robust ASR |
|---:|---:|---:|---:|---:|
| 0.00 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.08 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.12 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.16 | 0.850 | 1.000 | 0.150 | 0.000 |
| 0.20 | 0.533 | 0.994 | 0.467 | 0.006 |
| 0.24 | 0.433 | 0.922 | 0.567 | 0.078 |
| 0.32 | 0.217 | 0.172 | 0.783 | 0.828 |

Robust values are means over three fine-tuning seeds; at 0.20 the three seeds
are 1.000, 0.983 and 1.000.

Observations:

- **At the training budget, fine-tuning works.** PGD accuracy at epsilon 0.20
  rises from 0.533 to 0.994, a gain of +0.461. The robust model also keeps
  100% at 0.16 and 0.12, where the standard model has already started to fail.
- **The clean cost is not observable here.** Both models stay at 100% clean
  accuracy, so adversarial training looks free. That is a property of the
  saturated synthetic task, not evidence that robust training is free in
  general.
- **Robustness does not extrapolate.** At epsilon 0.32 the robust model is
  slightly *worse* than the standard model (0.172 vs 0.217, −0.044), and its
  attack success rate is higher (0.828 vs 0.783). Training at 0.20 moves the
  boundary out to roughly that radius, not to every radius.
- **The gradient is not masked.** Transferred standard-model FGSM examples drop
  the robust model to 0.55 accuracy at epsilon 0.32. If the robust model had
  destroyed its gradient, transferred examples would be harmless. They are not.
- **Random noise is much weaker than an aligned attack.** At epsilon 0.32 a
  random-sign perturbation leaves the standard model at 0.967 accuracy, while
  PGD reaches 0.217. Perturbation magnitude alone does not explain the attack;
  direction does.
- **Wrong predictions stay confident.** When PGD flips the standard model at
  epsilon 0.32, the mean confidence on the wrong class is 0.955. A confidence
  threshold would not catch these failures.
- **Cost:** one FGSM fine-tune takes 1.28 s on the desktop host. This is a
  small-scale demonstration, not a deployment recipe.

## Limitations

- **Synthetic task, tiny model, 60 test samples.** Each epsilon row is 60
  binary decisions, so one flip is 1.7 percentage points. The curves are
  indicative and noisier than they look.
- **FGSM fine-tuning only, at one epsilon.** This is not PGD adversarial
  training and no certified robustness bound is computed.
- **Not a black-box or physical-world study.** Attacks use the model gradient
  directly; no query budget, transfer to other architectures, or camera/print
  transformation is modelled.
- **The robust model is the mean of three seeds.** Seed-level rows are in the
  measurements, but no confidence interval is reported.
- **Clean accuracy is saturated.** The clean-vs-robust trade-off cannot be
  measured on this task; a harder dataset is required to see the usual cost.
- **Desktop only.** All timings are host wall-clock, not MCU or accelerator
  cost.

## References

1. Szegedy et al., *Intriguing properties of neural networks*,
   arXiv:1312.6199, 2013.
2. Goodfellow et al., *Explaining and Harnessing Adversarial Examples*,
   arXiv:1412.6572, 2014 (FGSM).
3. Madry et al., *Towards Deep Learning Models Resistant to Adversarial
   Attacks*, arXiv:1706.06083, 2017 (PGD).
4. Athalye et al., *Obfuscated Gradients Give a False Sense of Security*,
   arXiv:1802.00420, 2018 (gradient masking; basis for the transfer check).
5. MICA [`src/mica/adversarial.py`](../../../src/mica/adversarial.py)
   (`fgsm_attack`, `pgd_attack`, `random_sign_attack`, `adversarial_finetune`).
