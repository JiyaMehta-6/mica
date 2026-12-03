# 13 — Power & Energy Profiling

## Scope

Energy is the real currency of battery-powered inference. This domain covers
active and idle power, energy per inference, sleep/wake costs, duty cycling,
current measurement and battery-life estimation.

## Questions

- How much energy does one inference cost, including wake-up and radio/sensor
  overhead?
- What duty cycle is required to reach a target battery life?
- Is it better to infer less often with a larger window, or more often with a
  smaller one?
- How do measurement bandwidth and shunt choice affect the result?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `energy-model` | Transparent energy model over measured/assumed current states; sensitivity analysis | Simulated-hardware |
| `duty-cycle` | Active/sleep duty cycle and battery-life estimate with stated assumptions | Simulated-hardware |
| `sleep-wake` | Model wake-up energy and its share of a short inference | Simulated-hardware |
| `measurement-protocol` | Shunt/instrument procedure and uncertainty budget for a real board | Hardware protocol |

## Measurement notes

Every simulated energy result lists its current, voltage and timing constants
and where they came from. Battery-life figures are estimates with capacity and
derating stated. Physical measurements use the `hardware` kind and include
instrument, shunt, sample rate and supply voltage.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
