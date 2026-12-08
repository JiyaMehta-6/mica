# Energy per Inference from a State Model

## Objective

Break one inference cycle into its power states and answer three questions from
a single transparent budget: where does the energy go, how long does a 200 mAh
cell last, and how sensitive is the result to the compute current and duration?

## Background

For a constant supply voltage `V`, the energy of a state with current `I` held
for `t` is `E = V · I · t`. A cycle is a sequence of such states. The mean
current is total energy divided by total cycle time, so battery life follows
from the usable cell capacity:

```
usable_mAh = capacity_mAh · derating
life_h = usable_mAh / mean_current_mA
```

This is the simplest useful energy model. It ignores converter efficiency
variation, voltage droop, temperature and current transients, but it makes the
dominant term obvious before any hardware exists.

## Method

| Item | Value |
|---|---|
| Supply | 3.3 V |
| Cycle | 1,000 ms, one inference |
| Deep sleep | 5 µA for 981.8 ms |
| Sensor acquisition | 0.9 mA for 5 ms |
| Compute | 8.5 mA for 1.2 ms |
| Radio transmit | 18 mA for 12 ms |
| Cell | 200 mAh, derated to 0.85 |
| Sensitivity sweep | compute current or duration × 0.5 … 1.5 |
| Seed | 2026 |

All constants are assumptions from `config.json`. The experiment is labelled
`simulated-hardware`; no board, cell or instrument was used.

## How to run

```bash
python -m mica run power-profiling --experiment energy-model
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and three figures under `results/figures/`.

## Results

Measured 2026-12-07, run `20261207T110911Z-d4cff95d`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| State | Current | Duration | Energy | Share |
|---|---:|---:|---:|---:|
| Deep sleep | 5 µA | 981.8 ms | 0.01620 mJ | 2.08% |
| Sensor | 0.9 mA | 5 ms | 0.01485 mJ | 1.91% |
| Compute | 8.5 mA | 1.2 ms | 0.03366 mJ | 4.33% |
| Radio | 18 mA | 12 ms | 0.71280 mJ | 91.68% |
| **Total** | | **1,000 ms** | **0.77751 mJ** | **100%** |

Mean current is **0.2356 mA**, giving **721.5 h (30.1 days)** on a 200 mAh cell
derated to 0.85. Removing the radio and extending sleep by its 12 ms raises the
estimate to **8,643 h (360 days)**.

Sensitivity is exactly linear because every term is constant:

| Compute current or duration × | Energy | Mean current | Battery life | Δ energy |
|---:|---:|---:|---:|---:|
| 0.50 | 0.76068 mJ | 0.2305 mA | 737.5 h | −2.16% |
| 0.75 | 0.76909 mJ | 0.2331 mA | 729.4 h | −1.08% |
| 1.00 | 0.77751 mJ | 0.2356 mA | 721.5 h | 0.00% |
| 1.25 | 0.78592 mJ | 0.2382 mA | 713.8 h | +1.08% |
| 1.50 | 0.79434 mJ | 0.2407 mA | 706.2 h | +2.16% |

Observations:

- **The radio owns this cycle.** At 91.7% of the energy it is 21× the compute
  energy. Optimising the inference arithmetic by 50% would change total energy
  by about 2.2%, not 50%.
- **Compute is small but not irrelevant.** It is the second largest state at
  4.3%; the sensor and sleep each contribute about 2%.
- **Sleep current is cheap only because the duty cycle is short.** 5 µA for
  982 ms costs 0.0162 mJ; at 1 mA it would cost 3.24 mJ, more than four cycles.
- **Battery life is dominated by the radio too.** Removing it multiplies life
  by 12×, which is why the transmission schedule is a first-class design
  decision, not an afterthought.
- **The sensitivity is a straight line.** With everything else fixed, the
  model is linear in compute current and duration. That is a property of the
  model, not evidence that real hardware is linear.

## Limitations

- **No measurement.** Currents, durations, voltage and cell derating are assumed
  constants. The battery life is a budget estimate, not a discharge test.
- Constant current per state. Real MCU current depends on instruction mix,
  flash access and radio power ramps.
- The 3.3 V rail is constant. A real cell falls from about 4.2 V to 3.0 V, and a
  converter's efficiency depends on load.
- No temperature, age, self-discharge or cutoff-voltage model beyond the single
  0.85 derating.
- The radio is modelled as one 12 ms burst at 18 mA; real radios have ramp,
  retry, acknowledgement and sleep-transition costs.
- The cycle contains exactly one inference and one transmission. Different
  batching or event-triggered transmission changes the shares.
- A single inference is not a workload; this says nothing about throughput or
  sustained thermal behaviour.

## References

1. Horowitz and Hill, *The Art of Electronics*, 3rd edition, Cambridge
   University Press, 2015 (power, shunt sensing and supply budgeting).
2. Sinha and Chandrakasan, *Dynamic Power Management in Wireless Sensor
   Networks*, IEEE Design & Test of Computers, 2001.
3. Rakhmatov and Vrudhula, *Energy Management for Battery-Powered Embedded
   Systems*, ACM Transactions on Embedded Computing Systems, 2003.
4. MICA [`src/mica/power.py`](../../../src/mica/power.py) (energy and battery
   helpers).
5. MICA [`13-power-profiling/experiments/duty-cycle`](../duty-cycle/) (battery
   life across inference periods).
