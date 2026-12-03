# 14 — Thermal & Frequency Characterization

## Scope

Performance is not constant. Clock frequency, supply voltage and temperature
interact; sustained workloads can throttle. This domain models and, where
possible, measures frequency scaling, thermal behaviour and sustained inference
performance.

## Questions

- How does inference time scale with clock frequency, and where does memory
  access stop the scaling?
- How long can a board sustain peak inference before throttling?
- What is the latency penalty at steady-state temperature?
- How should a benchmark report frequency and thermal state?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `frequency-scaling` | Cycle-count model plus host frequency scaling experiment; identify the non-scaling component | Simulated + desktop |
| `thermal-model` | Lumped thermal model of a board under sustained load; time-to-throttle | Simulated-hardware |
| `sustained-performance` | Protocol and analysis for a 30-minute hardware run | Hardware protocol |

## Measurement notes

The thermal model is explicitly a model, not a measurement. Its parameters
(thermal resistance, heat capacity, ambient) are documented and their sources
stated. Hardware results require ambient temperature, enclosure, clock and the
throttling policy.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
