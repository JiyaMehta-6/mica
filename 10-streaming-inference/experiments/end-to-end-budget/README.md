# End-to-End Streaming Budget: Latency, Deadline, Energy and Fallback

## Objective

This capstone joins the whole pipeline — frame acquisition, preprocessing,
inference, temporal aggregation, decision and power accounting — into one
budget, and asks three questions together:

1. Where does the time go on the desktop host, stage by stage?
2. Does the same pipeline fit a stated microcontroller deadline, and how often
   would it miss under compute jitter and stalls?
3. What happens to accuracy, cycles and energy when 30% of frames are dropped
   and the system falls back to a cheaper path?

It is deliberately two experiments in one: measured desktop wall-clock, and an
explicit target model. The two are kept separate and never presented as the same
number.

## Background

A streaming classifier is a chain of costs, not a single inference. A frame must
be acquired into a ring buffer, normalised, run through the network, possibly
smoothed over a window, turned into a decision and then paid for in energy over a
duty cycle. Each stage has a different bottleneck: model arithmetic usually
dominates, but preprocessing and decision logic can matter when the model is
tiny, and sleeping still costs something over a long period.

Missing frames are normal in a camera or sensor stream. A robust system does not
assume a full window. The policies tested here are:

- **full** — always run the four-frame window ensemble;
- **single** — always run one frame;
- **adaptive** — use the four-frame window, but switch to one frame when the
  recent four-frame drop rate exceeds 0.25;
- **rule** — a cheap variance heuristic that compares row and column variance to
  guess the orientation, used as a low-cost reference.

The target model is not measured silicon. It states its assumptions: a 16 MHz
Cortex-M0-class core, 30 cycles per MAC, 2,000 cycles of per-layer overhead, and
fixed acquire/preprocess/decision costs. The purpose is to make the arithmetic
auditable, not to predict a particular vendor's benchmark.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters, 21,619 MACs, 6 layers |
| Data | 900 synthetic 8×8 images, 75/25 split, seed 2026, noise 0.7 |
| Stream | 225 held-out images × 6 repeats = 1,350 frames |
| Window | 4 frames |
| Drop model | Independent 30% target rate, hold-last replacement |
| Realised drop rate | 27.33% |
| Adaptive threshold | recent 4-frame drop rate > 0.25 |
| Acceptance threshold | max softmax ≥ 0.90 |
| Desktop timing | 800 samples, 50 warm-up, `time.perf_counter_ns` |
| Target clock | 16 MHz |
| Target MAC cost | 30 cycles/MAC |
| Target layer overhead | 2,000 cycles/layer |
| Target acquire / preprocess / decision | 400 / 8 per pixel / 300 cycles |
| Target rule cost | 200 + 2 per pixel cycles |
| Jitter model | lognormal, σ = 0.05 |
| Stall model | 2% chance of ×1.5 compute time |
| Deadline simulation | 5,000 frames per path |
| Periods | 33.3, 50, 66.7, 100, 200 ms |
| Battery | 3.3 V, 12 mA active, 0.02 mA sleep, 2,000 mAh, 0.8 derating |
| Operating period | 200 ms |

The committed `config.json` holds every constant plus the full drop mask, so the
stream can be audited and replayed.

## How to run

```bash
python -m mica run streaming-inference --experiment end-to-end-budget
```

Runtime is about 30–40 seconds on the desktop host. Outputs `results/latest.json`,
`results/metrics.csv`, `results/runs/<run-id>.json` and five figures.

## Results

Measured 2026-12-07, run `20261207T111158Z-00e40cdd`, desktop, Python 3.14.7,
NumPy 2.5.5. The environment kind is `desktop`; the target model is labelled
`estimated_*` and `simulated_*` throughout.

### Desktop per-stage latency (host CPU, four-frame window)

| Stage | P50 ms | P90 ms | P99 ms | CV |
|---|---:|---:|---:|---:|
| Acquire into ring buffer | 0.0027 | 0.0044 | 0.0064 | 0.53 |
| Preprocess (uint8 → float32) | 0.0067 | 0.0135 | 0.0272 | 0.51 |
| Inference, four frames | 0.6593 | 1.2357 | 1.3592 | 0.30 |
| Decision (softmax mean + argmax) | 0.0640 | 0.1663 | 0.2257 | 0.50 |
| **Full end-to-end** | **0.8253** | — | **1.6278** | — |

The full pipeline P99 has a 95% bootstrap interval of **1.6050–1.6579 ms**
(1,000 resamples). Inference is **79.9%** of the end-to-end P50. Acquire and
preprocess are small on the host because they are vectorised NumPy operations;
they are not representative of an MCU driver.

**These are desktop numbers.** They say nothing about Cortex-M cycles, flash
wait states or interrupt latency.

### Estimated target budget (16 MHz model)

| Path | Cycles/decision | Estimated active ms | Estimated min period (P99) | 100 ms miss rate | 200 ms miss rate |
|---|---:|---:|---:|---:|---:|
| Full (4 frames) | 2,643,492 | 165.22 | 243.95 | 100% | 1.76% |
| Single (1 frame) | 661,782 | 41.36 | 61.07 | 0% | 0% |
| Adaptive | 2,022,556 | 126.41 | 186.64 | 100% | 0.16% |
| Rule | 1,540 | 0.096 | 0.142 | 0% | 0% |

One inference frame costs 660,570 cycles; the fixed acquire, preprocess and
decision work adds 1,212 cycles to the single-frame path. The full path is almost
exactly four inferences plus that fixed work.

The deadline simulation adds 5% lognormal jitter and a 2% chance of a 1.5×
stall. At a 100 ms period the full and adaptive paths always miss; the
single-frame path meets it with a P99 completion of 61.07 ms. At 200 ms the full
path misses 1.76% and the adaptive path 0.16%, because their P99 tail exceeds the
200 ms budget even though their medians fit.

### Accuracy and coverage on the drop stream

| Path | Accuracy | Coverage | Accuracy when accepted | Mean confidence | Fallback fraction |
|---|---:|---:|---:|---:|---:|
| Full | 0.8178 | 0.634 | 0.938 | 0.874 | 0.00 |
| Single | 0.8089 | 0.725 | 0.902 | 0.910 | 0.00 |
| Adaptive | 0.8185 | 0.664 | 0.924 | 0.886 | 31.3% |
| Rule | 0.8896 | 0.301 | 0.963 | 0.843 | 0.00 |

Clean single-frame accuracy on the held-out images is 0.8089; the full stream is
therefore only a small improvement (+0.9 points) over the single-frame path.
The adaptive policy matches the full path while avoiding 31.3% of the
four-frame inferences.

### Estimated energy at 200 ms

| Path | Active ms | Estimated energy/frame | Estimated battery life |
|---|---:|---:|---:|
| Full | 165.22 | 6.545 mJ | 161.3 h |
| Single | 41.36 | 1.648 mJ | 640.6 h |
| Adaptive | 126.41 | 5.011 mJ | 210.7 h |
| Rule | 0.096 | 0.017 mJ | 62,099 h |

These are duty-cycle estimates on a stated cell, not measurements. Battery life
uses 1,600 mAh of usable capacity after derating.

Observations:

- **The desktop and the target tell different stories, and both matter.** The
  host runs the full pipeline in 0.83 ms at the median; the 16 MHz model
  estimates 165 ms of active time for the same work. The ratio is ~200×. Neither
  number predicts the other; publishing only one would mislead.
- **Inference dominates compute, preprocessing does not.** On both the host and
  the cycle model the network is about 80–99.9% of the working path. Optimising
  the pixel loop is not the first lever; reducing frames or MACs is.
- **A 100 ms deadline splits the design space.** Full and adaptive both miss it;
  single-frame fits with a 61 ms P99. If 10 fps is a hard requirement, the
  four-frame ensemble is not deployable on this target class.
- **The 200 ms deadline is feasible but not comfortable.** The full path's median
  fits, yet its P99 tail misses in 1.76% of simulated frames. The adaptive path
  cuts that to 0.16% by avoiding some four-frame bursts.
- **Adaptive is the best accuracy/cost compromise on this stream.** It matches
  the full path's accuracy (0.8185 vs 0.8178) at 77% of the cycles and 77% of the
  energy, and its fallback rate is close to the realised drop rate.
- **The single-frame path is cheaper but slightly less accurate and less
  selective.** Accuracy falls 0.9 points and accepted accuracy from 0.938 to
  0.902, while coverage rises because confidence is higher on one frame. A
  coverage/accuracy trade-off is explicit, not hidden.
- **The variance rule wins on this task — and that is a warning, not a result.**
  The rule reaches 0.8896 accuracy at 1,540 cycles, beating the CNN. The
  synthetic orientation task is exactly the kind of problem a row/column
  variance heuristic solves, so this does not generalise. It is included as a
  cheap reference, and the caveat is part of the result.
- **Dropping frames costs accuracy, but not catastrophically.** The realised
  27.3% drop rate with hold-last still leaves the full path at 0.818. A zero-fill
  policy was not used here; the streaming domain's `missing-samples` experiment
  shows that fill policy can matter more than the drop rate alone.

## Limitations

- **Desktop measurements are not MCU measurements.** Host wall-clock depends on
  Python, NumPy and OS scheduling. The target numbers are an explicit model with
  stated assumptions, not silicon data.
- **The cycle model is linear and optimistic.** 30 cycles/MAC and 2,000
  cycles/layer are round assumptions. Real kernels have memory stalls, SIMD
  differences, flash wait states and driver overhead.
- **The deadline simulation is a noise model, not a trace.** Lognormal jitter and
  a fixed stall probability are plausible but invented; 5,000 frames gives
  smooth-looking miss rates that are still model output.
- **The stream is synthetic and correlated.** Each image is repeated six times,
  so the 1,350 frames are not 1,350 independent samples. The effective sample
  size is closer to the 225 distinct images.
- **The task is saturated in the wrong direction for the CNN.** At noise 0.7 the
  CNN only reaches ~0.81 while a trivial variance rule reaches ~0.89. This is a
  property of the synthetic orientation task, not evidence that heuristics beat
  learned models.
- **Hold-last is one drop policy.** Zero-fill, interpolation or dropping the
  whole window would produce different accuracy and different cycle counts.
- **Energy is a duty-cycle estimate.** No cell, board, converter efficiency or
  temperature effect was measured. The 0.02 mA sleep current and 12 mA active
  current are assumptions.
- **No memory model.** Flash, RAM, stack and tensor arena sizes are not reported;
  a deployment decision needs them.
- **The adaptive threshold is fixed at 0.25.** It was not tuned; a different
  threshold moves the fallback rate and the accuracy/cost point.

## References

1. MICA [`10-streaming-inference`](../../README.md) for ring buffers, missing
   samples and windowing.
2. MICA [`12-latency-profiling/experiments/measurement-variance`](../../../12-latency-profiling/experiments/measurement-variance/)
   for why single-session P99 comparisons are fragile.
3. MICA [`13-power-profiling/experiments/energy-model`](../../../13-power-profiling/experiments/energy-model/)
   for the state-based energy model and units.
4. MICA [`src/mica/streaming.py`](../../../src/mica/streaming.py),
   [`src/mica/power.py`](../../../src/mica/power.py) and
   [`src/mica/benchmarking.py`](../../../src/mica/benchmarking.py).
5. Horowitz, *Computing's Energy Problem (and what we can do about it)*,
   ISSCC 2014 (order-of-magnitude intuition for compute versus I/O energy).
