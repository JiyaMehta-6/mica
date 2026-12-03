# Benchmark Methodology

MICA publishes measured results, not marketing numbers. This document defines
how measurements are taken and reported. Deviations are allowed, but must be
documented in the experiment.

## Measurement classes

| Class | Definition | Valid claims |
|---|---|---|
| `desktop` | Host CPU and a desktop runtime (Python, ONNX Runtime, etc.) | Algorithmic cost, numerical error, relative trends on the host |
| `simulated-hardware` | A documented model of a target (clock, memory, energy per operation) | Budget exploration and sensitivity analysis |
| `hardware` | Physical board, recorded provenance | Performance of that board and configuration |

A desktop result must not appear in a table headed "MCU latency". A simulated
model must state its assumptions and where the constants came from. A hardware
result must include the full environment record.

## Environment record

Every result captures, automatically where possible:

- Timestamp, platform, machine, processor, CPU count.
- Python version and executable, package versions.
- Experiment domain, name, kind, seed and full configuration.
- For hardware: board, processor, clock, framework, compiler, optimisation
  flags, input shape, iterations and measurement method.
- For power: supply voltage, temperature, shunt or instrument details.

`mica.results.capture_environment(kind="hardware", overrides=…)` rejects an
incomplete hardware record.

## Latency

### Procedure

1. Fix the model, input shape, batch size, thread count and preprocessing.
2. Warm up for a documented number of iterations (default in MICA experiments:
   at least 10% of measured iterations, minimum 20).
3. Measure each iteration individually with a monotonic clock.
4. Keep raw samples. Do not publish only the mean.
5. Report cold start separately: first call including allocation, code loading
   and cache effects.
6. Pin the process to a core if the platform permits, and record that choice.
7. Record governor/power mode on Linux and Windows power plan if relevant.
8. Repeat the whole run at least three times on different occasions for
   stability evidence.

### Statistics

Report at minimum:

| Statistic | Why |
|---|---|
| count | Sample size must be visible |
| mean and standard deviation | Central tendency and spread |
| P50 | Typical behaviour |
| P90 / P99 | Tail behaviour relevant to deadlines |
| min / max | Range and outliers |
| throughput | Inferences per second from the measured distribution |

Percentiles from fewer than ~100 samples are unstable; say so. The 99th
percentile of 50 samples is simply the maximum, not a reliable tail estimate.

### Deadlines

A deadline claim needs:

```text
worst-case observed latency < deadline − safety margin
```

and a statement about the observation period. "Never exceeded 8 ms in 10,000
inferences" is an empirical bound on that workload, not a formal worst-case
execution time analysis. Formal WCET requires static analysis and is out of
scope for the Python experiments.

### What invalidates a latency comparison

- Different input shapes, batch sizes or preprocessing.
- Different runtime, compiler flags or optimisation settings.
- Comparing cold start with steady state.
- Comparing a quantised model with a float model without noting accuracy.
- Running while the machine is thermally throttled or under unrelated load.
- Reporting one sample.

## Memory

Distinguish:

1. **Static model size** — weights and metadata; often measurable from the file.
2. **Arena / heap requirement** — runtime working memory; measured with the
   runtime's reporting API when available.
3. **Estimated peak activation memory** — derived from tensor shapes and a
   documented allocation/liveness model.
4. **Actual peak SRAM** — measured by watermarking, stack painting or a linker
   map plus runtime instrumentation.

Report which one is used. An estimator must document its assumptions (alignment,
double buffering, operator temporaries, allocator overhead). A model file size
is not an SRAM measurement.

## Power and energy

- Record supply voltage and current measurement method.
- Sample current fast enough for the inference duration; state the sample rate.
- Integrate instantaneous power over the inference window:

```text
E = ∫ V(t) · I(t) dt ≈ Σ V_i · I_i · Δt
```

- Report energy per inference in millijoules, with the active window defined.
- Separately report sleep current, wake-up energy and average duty-cycled power.
- Include the measurement instrument's burden voltage and own consumption when
  material.
- Estimate battery life from a stated duty cycle, not from active current alone:

```text
I_avg = (I_active · t_active + I_sleep · t_sleep) / (t_active + t_sleep)
```

- State the battery capacity assumption and derating. Label the result as an
  estimate.

## Thermal and frequency

- Record ambient temperature and enclosure if any.
- Record clock frequency and how it was set.
- For sustained workloads, report latency over time until steady state, not
  only the first minute.
- If throttling occurs, report the time to onset and the frequency trajectory.
- Do not extrapolate desktop thermal behaviour to a board.

## Accuracy and robustness

- Report the metric definition and macro/micro averaging.
- Use a held-out set; state its size and provenance.
- For quantisation, report both task accuracy and numerical error.
- For robustness, report the perturbation type, magnitude, seed and number of
  trials.
- Confidence intervals or standard deviations across seeds are preferred over a
  single run.
- Do not tune hyperparameters on the reported test set.

## Benchmark tables

Use this shape for comparisons:

| Configuration | Parameters | Model size | Accuracy | P50 latency | P99 latency | Peak RAM | Kind | Notes |
|---|---:|---:|---:|---:|---:|---:|---|---|
| … | … | … | … | … | … | … | desktop | … |

Every table caption states the measurement class, hardware/runtime, input shape,
iteration count and seed. If a cell is an estimate, mark it with `est.`.

## Result files

- `results/latest.json` — canonical latest run.
- `results/runs/<run-id>.json` — immutable history.
- `results/metrics.csv` — tidy scalar metrics.
- `results/measurements.csv` — optional per-iteration samples, when large.
- `results/figures/` — plots generated from the above.

Aggregated cross-experiment tables live under `benchmarks/reports/` and name
their source runs.

## Reporting anti-patterns

- A mean with no distribution.
- A speed-up claim without accuracy and configuration.
- Mixing classes in one comparison.
- Omitting failed runs.
- "Typical" values with no count.
- Rounding a measurement to more precision than the instrument supports.
- Presenting a simulation as silicon data.
- Publishing a benchmark without the code that produced it.
