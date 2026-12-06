# Watchdog Timeout versus False Resets and Detection Latency

## Objective

Quantify the trade-off every watchdog configuration faces: a short timeout
detects a hang quickly but fires during normal scheduling jitter; a long timeout
avoids false resets but leaves the system hung longer. The experiment sweeps
timeouts against 50,000 healthy heartbeat gaps and a model of a stopped
heartbeat.

## Background

A watchdog is a counter that must be kicked before it expires. If the kick
stops, the counter overflows and resets the system. The gap between kicks is
never perfectly constant: interrupts, flash waits and higher-priority tasks
delay it. If the timeout is close to the typical gap, healthy operation trips
the watchdog.

For a fault that stops the heartbeat, the time from fault to reset depends on
where in the interval the fault lands:

```
detection_latency = timeout − time_since_last_kick
```

If the fault lands uniformly in the interval, the mean detection latency is
`timeout / 2` and the worst case is `timeout`.

## Method

| Item | Value |
|---|---|
| Heartbeat gaps | 50,000 |
| Median gap | 10 ms |
| Jitter | lognormal, σ = 0.35 |
| Timeout sweep | 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50 ms |
| Detection trials per timeout | 2,000 |
| Seed | 2026 |

A false reset is a healthy gap longer than the timeout. Detection latency is
sampled with a uniform fault phase in `[0, timeout]`. This is a
`simulated-hardware` model; no watchdog peripheral or scheduler was used.

## How to run

```bash
python -m mica run fault-tolerance --experiment watchdog-model
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-06, run `20261206T143508Z-358ddb04`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Timeout (ms) | False resets / 1000 | Mean detection (ms) | P95 detection (ms) |
|---:|---:|---:|---:|
| 6 | 928.26 | 2.97 | 5.67 |
| 8 | 737.72 | 4.03 | 7.61 |
| 10 | 500.10 | 4.99 | 9.40 |
| 12 | 302.00 | 5.97 | 11.40 |
| 16 | 88.82 | 8.14 | 15.05 |
| 20 | 23.50 | 10.03 | 19.07 |
| 25 | 4.32 | 12.50 | 23.73 |
| 30 | **0.82** | **14.76** | 28.21 |
| 40 | 0.02 | 20.43 | 37.98 |
| 50 | 0.00 | 25.29 | 47.45 |

Healthy gap statistics: mean 10.63 ms, P99 22.61 ms, longest 40.74 ms.

| Metric | Value |
|---|---:|
| Timeout for ≤1 false reset per 1,000 | 30 ms |
| Timeout for ≤1 false reset per 10,000 | 40 ms |
| Mean detection at 30 ms | 14.76 ms |
| False resets at 10 ms | 500.1 / 1000 |
| False resets at 20 ms | 23.5 / 1000 |

Observations:

- **A timeout at the median gap is a coin flip.** At 10 ms, 50.0% of healthy
  gaps are longer than the timeout, so the watchdog resets the system about
  every other kick. Setting the timeout to the typical task period is a common
  mistake and is unusable.
- **P99 is not enough.** The P99 gap is 22.6 ms, but a 25 ms timeout still
  produces 4.3 false resets per 1,000 gaps. Tail events beyond P99 dominate the
  false-reset rate because every gap is a chance to trip.
- **1 per 1,000 needs a 30 ms timeout, about 3× the median.** That gives a mean
  detection latency of 14.76 ms and a worst case of 30 ms. This is the knee of
  the curve for this jitter model.
- **1 per 10,000 needs 40 ms.** Detection slows to 20.4 ms mean and 40 ms worst
  case. The improvement from 0.82 to 0.02 false resets per 1,000 costs about
  5.7 ms of extra detection time.
- **The longest observed gap bounds the truly safe timeout.** One gap reached
  40.74 ms, so no timeout at or below 40 ms is guaranteed false-reset-free over
  this sample. A 50 ms timeout has zero misses but a 25 ms mean detection delay.
- **There is no setting that is both fast and false-free.** The useful choice
  is a documented risk budget: pick the false-reset rate you can tolerate, then
  read off the detection latency. Reporting only the timeout hides the choice.
- **Detection latency is not recovery time.** The reset itself, boot and model
  load are separate; the recovery-time experiment shows they can add hundreds
  of milliseconds.

## Limitations

- **Heartbeat model, not an inference deadline.** The watchdog is kicked by a
  periodic task; a design that kicks after every inference has a different gap
  distribution and a different failure mode.
- Gaps are synthetic lognormal samples. Real scheduler latency has bursts,
  priority inversion and occasional multi-second stalls that a single
  lognormal does not capture.
- No watchdog window (lower and upper bounds), separate clock source, reset
  cause register or brown-out detector.
- The fault is assumed to stop kicks immediately. A fault that corrupts the
  kick value, resets the counter, or keeps kicking while the application is
  dead is not modelled.
- Detection latency ignores the case where a false reset happens before the
  fault; that is covered by the false-reset curve, not combined into a single
  availability number.
- No reset latency, boot time or state loss is included here.
- Two thousand detection samples per timeout; the P95 values have sampling
  noise.
- Simulated hardware only.

## References

1. Tanenbaum and Bos, *Modern Operating Systems*, 4th edition, Pearson, 2014
   (watchdog timers and recovery).
2. Koopman, *Embedded Systems Design* (watchdog design and failure modes).
3. MICA [`src/mica/faults.py`](../../../src/mica/faults.py) (gap generation,
   watchdog statistics and detection latency).
4. MICA [`19-fault-tolerance/experiments/recovery-time`](../recovery-time/)
   (what happens after the reset).
