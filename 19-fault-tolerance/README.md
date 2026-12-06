# 19 — Fault Tolerance & Recovery

## Scope

Embedded inference has to survive faults: a hung task, a corrupted weight, a
sensor that returns NaN. This domain measures three things that a fault-tolerance
design has to balance:

- the watchdog timeout trade-off between false resets and detection latency;
- how much of a fault is caught by simple checks (NaN, checksums) and how much
  corrupts predictions silently;
- how long recovery takes after a fault, for different strategies and model
  sizes.

The watchdog and recovery experiments are `simulated-hardware` models with
documented stage assumptions. Fault injection is a `desktop` software
experiment. None of them exercises a real reset controller, watchdog peripheral
or memory cell.

## Questions

- What timeout avoids false watchdog resets while still detecting a hang
  quickly, and how much detection latency does each additional nine of
  reliability cost?
- Which faults change predictions, which are caught by a non-finite check or a
  parameter checksum, and which corrupt output silently?
- How much downtime does a cold boot, a task restart or a warm standby cost, and
  how many inference deadlines does each miss?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`watchdog-model`](experiments/watchdog-model/) | False resets and detection latency versus timeout | Simulated hardware | Implemented |
| [`fault-injection`](experiments/fault-injection/) | NaN, stuck pixels, bit flips in inputs/activations/parameters; detection vs silent corruption | Desktop | Implemented |
| [`recovery-time`](experiments/recovery-time/) | Cold boot, cached restart and standby; P50/P99 and missed inference slots | Simulated hardware | Implemented |

Shared helpers live in [`src/mica/faults.py`](../../src/mica/faults.py):
lognormal heartbeat gaps, watchdog statistics, detection latency, float32 bit
flips, deterministic per-sample injection, CRC-32 parameter checksums, staged
recovery-time sampling and percentile summaries.

## Measured summary

Run on 2026-12-06, Python 3.14.7, NumPy 2.5.5.

**Watchdog** (`20261206T143508Z-358ddb04`): with 10 ms median heartbeat gaps
and lognormal jitter σ 0.35, a 10 ms timeout fires on **50.0%** of healthy gaps
— setting the timeout at the task period is a coin flip. A 20 ms timeout still
gives 23.5 false resets per 1,000 gaps. Reaching 1 per 1,000 needs a **30 ms**
timeout, which detects a hang in 14.8 ms on average and 30 ms worst case;
1 per 10,000 needs 40 ms. The healthy P99 gap of 22.6 ms is not enough because
every gap is an independent chance to trip.

**Fault injection** (`20261206T143510Z-8c130328`): an input NaN always trips the
non-finite check but already changes **66.7%** of predictions. A stuck pixel is
invisible to that check and produces a small silent rate (0.007%). Input bit
flips are detected in 90% of trials mainly because they often produce non-finite
outputs; activation bit flips are detected in only **46.3%** of trials and
silently corrupt 0.97% of samples. An unchecked parameter bit flip changes 2.06%
of predictions and leaves 1.22% silently corrupted; the same faults with a CRC-32
check give **1.00** detection and **0.00** silent corruption.

**Recovery time** (`20261206T143511Z-8ec52a8a`): cold boot is 52 ms for a
0.1 MB model but **1037 ms P50 / 1312 ms P99** at 16 MB, because load and CRC
scale with size. Verifying the 16 MB model costs 193 ms; cached restart is 12 ms
and warm standby 8.6 ms at any size. A cold 16 MB recovery misses about **52**
inferences in a 20 ms loop; cached and standby miss none on average.

## What the experiments establish

- A watchdog timeout equal to the task period is unusable: half of healthy
  gaps trip it. The safe timeout is several times the median, and the price is
  detection latency.
- False resets and detection latency trade directly. There is no setting that
  is both fast and false-free; the right choice is a documented risk budget.
- Non-finite checks catch NaN but not stuck pixels, and they miss many finite
  bit-flip outcomes. Detection must be sized to the fault, not assumed.
- A CRC-32 over parameters converts a 1.2% silent-corruption rate into zero, at
  a measurable boot-time cost. Integrity checking is a design decision with a
  price, not a free property.
- Recovery cost scales with model size on a cold boot and is size-independent
  for cached/standby paths that keep the model resident.
- Mean recovery hides deadline impact. P99 cold boot is 26% above P50, and a
  one-second stall is dozens of missed control updates, not a rounding error.

## Important limits

- **Models, not hardware.** Watchdog and recovery use documented synthetic
  times. No reset controller, watchdog window, brown-out detector, bootloader,
  flash part or RTOS was exercised.
- Heartbeat gaps are lognormal. Real scheduling latency has bursts and
  priority inversion that a single distribution does not capture.
- Fault injection flips software bits. No radiation, voltage glitch, stuck-at
  cell, bus error or ageing; one fault per trial, no correlated faults.
- Detection is batch-level in fault injection: one non-finite element flags the
  whole trial, which is generous. Per-sample detection would show more silent
  corruption.
- Only CRC-32 is tested. It catches random bit flips, not tampering; Domain 20
  covers signed integrity.
- Recovery excludes cache warming, DMA overlap, compression, partial reload and
  energy cost.
- Missed slots are `floor(recovery / period)` with no queue or phase model.
- The model is tiny and the task easy; bit-flip rates and thresholds do not
  transfer to other networks.
- Small sample counts (80 fault trials, 400 recovery trials, 2,000 detection
  samples) give visible sampling noise near the reported extremes.

## Status

**Implemented (simulated hardware + desktop).** Three experiments with committed
results, figures and regression tests. Real watchdog hardware, brown-out
behaviour, flash corruption and board-level recovery measurement remain
hardware-phase work.
