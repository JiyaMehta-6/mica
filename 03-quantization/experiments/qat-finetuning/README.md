# Quantisation-Aware Fine-Tuning versus Post-Training Quantisation

## Objective

Test whether fine-tuning through a fake quantiser actually recovers accuracy lost
to post-training quantisation (PTQ) on the reference CNN — and, when accuracy is
already saturated, whether it reduces the more sensitive logit drift. Three SGD
schedules are compared at 8-bit and 4-bit weights.

## Background

PTQ rounds a trained float model once and accepts the resulting error. QAT keeps
the rounding in the forward pass and lets the loss see it, so gradients can move
weights toward values that survive quantisation. The standard trick is the
straight-through estimator (STE): the forward pass uses quantised weights, while
the backward pass passes the gradient through the rounding operation unchanged.

The usual story is "QAT recovers accuracy at low bit width". That story needs a
task where PTQ actually loses accuracy. This experiment deliberately uses a small
synthetic task on which PTQ is already perfect, so the honest question becomes:
what does fine-tuning do to the *numerical* error when accuracy cannot improve?

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters, 21,619 MACs |
| Data | 240 synthetic 8×8 images, 75/25 split, seed 2026, noise 0.15 |
| Calibration | First 80 training samples, INT8 activation ranges |
| Weight scheme | Per-channel symmetric, 8 or 4 bits |
| Activation scheme | Per-tensor symmetric INT8, fixed during QAT |
| Quantiser | Fake quantisation + straight-through estimator |
| Optimiser | SGD with momentum 0.9 |
| Schedules | conservative: lr 0.01, 20 epochs; moderate: lr 0.02, 40 epochs; aggressive: lr 0.05, 40 epochs |
| Seeds | 2026, 2027, 2028 |
| Batch size | 16 |
| Evaluation | 60 held-out samples, logit MAE/RMSE against FP32 |
| Measurement | desktop |

Each (bit width, schedule, seed) is an independent run. The reported value is the
mean over three seeds. Hyperparameters were fixed before the runs; no
configuration was selected on the test split.

SGD is used rather than Adam on purpose. Adam's normalised update moved weights
that were already saturated and inflated the logits, which made QAT look worse
for a reason unrelated to quantisation. SGD makes the step size depend on the
gradient magnitude, keeping already-correct weights close to their PTQ values.

## How to run

```bash
python -m mica run quantization --experiment qat-finetuning
```

Runtime is about 25 seconds on the desktop host. Outputs `results/latest.json`,
`results/metrics.csv`, `results/runs/<run-id>.json` and three figures.

## Results

Measured 2026-12-07, run `20261207T110218Z-b76416eb`, desktop, Python 3.14.7,
NumPy 2.5.5. All accuracies are 1.000, FP32 included.

### Logit drift from FP32

| Bits | Method | Logit MAE | Change vs PTQ | MAE std over seeds |
|---|---|---:|---:|---:|
| 8 | PTQ | 0.06012 | — | — |
| 8 | QAT conservative | **0.05551** | **−7.66%** | 0.00006 |
| 8 | QAT moderate | 0.08042 | +33.8% | 0.00195 |
| 8 | QAT aggressive | 0.13271 | +120.7% | 0.00144 |
| 4 | PTQ | 0.43709 | — | — |
| 4 | QAT conservative | 0.42547 | −2.66% | 0.00057 |
| 4 | QAT moderate | **0.31878** | **−27.07%** | 0.00019 |
| 4 | QAT aggressive | 0.32167 | −26.40% | 0.00127 |

Mean training time is 2.62 s per run on the desktop host (1.53–3.22 s depending
on the schedule; the 40-epoch schedules take about twice as long).

Observations:

- **Accuracy cannot see the intervention.** FP32, PTQ and every QAT run stay at
  100% on the 60-sample test split. The task is saturated, so accuracy is a
  useless discriminator and the experiment must use logit drift.
- **QAT helps at 4 bits and is schedule-sensitive at 8 bits.** The moderate
  4-bit schedule cuts logit MAE by 27.07% and the conservative 8-bit schedule
  cuts it by 7.66%. The aggressive 8-bit schedule more than doubles the error,
  because it moves already-well-rounded weights further than necessary.
- **More fine-tuning is not monotonically better.** At 4 bits, moderate and
  aggressive are nearly tied (0.31878 vs 0.32167); at 8 bits, aggressive is
  clearly the worst. The useful region depends on how much rounding error there
  is to repair.
- **PTQ is already strong at 8 bits.** A 7.66% logit improvement is real but
  small in absolute terms (0.0601 → 0.0555). If the deployment target only needs
  8-bit weights and accuracy is the only metric, PTQ may be the better
  engineering choice because it avoids a training loop entirely.
- **The 4-bit gap is where QAT earns its keep.** PTQ logit MAE is 0.437 and QAT
  brings it to 0.319, a 27% reduction. Weight MAE also falls from 0.0312 at PTQ
  to a visibly better rounded solution, though the experiment reports the
  end-to-end logit metric as the decision variable.
- **Seed variance is small.** The std over three seeds is at most 0.00195 logit
  units, so the ordering between schedules is not noise from initialisation.

## Limitations

- **One tiny model on one easy synthetic task.** Accuracy is saturated at 100%,
  so this experiment cannot show the classic "QAT recovers accuracy" result. It
  measures numerical drift instead, which is a different question.
- **Fake quantisation only.** Weights are quantised and dequantised before float
  arithmetic. No integer kernel, packing, requantisation or speed-up is measured.
- **Activations stay INT8.** The low-bit comparison varies weight bits only; an
  INT4 activation model could behave differently.
- **Three hand-picked schedules.** They span lr 0.01–0.05 and 20–40 epochs, not a
  full search. A different learning-rate schedule could beat all of them.
- **SGD momentum is fixed at 0.9.** No weight decay, dropout or early stopping is
  used; the reported final training loss is close to zero because the model can
  fit the small training set.
- **Desktop training only.** The 2.62 s is a host measurement and says nothing
  about on-device training cost or energy.
- **No calibrated uncertainty.** Three seeds give a std, not a confidence
  interval; the differences near 0.32 for the 4-bit schedules are within the
  observed seed spread.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for Efficient
   Integer-Arithmetic-Only Inference*, CVPR, 2018 (STE and fake quantisation).
2. Bengio et al., *Estimating or Propagating Gradients Through Stochastic
   Neurons for Conditional Computation*, arXiv:1308.3432, 2013.
3. Nagel et al., *A White Paper on Neural Network Quantization*,
   arXiv:2106.08295, 2021.
4. MICA [`src/mica/qat.py`](../../../src/mica/qat.py) (`QATSettings`,
   `fake_quantize`, `train_qat`, `deploy_qat_model`).
5. MICA [`03-quantization/experiments/int8-ptq`](../int8-ptq/) for the PTQ
   baseline and per-channel weight quantisation.
