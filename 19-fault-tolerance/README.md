# 19 — Fault Tolerance & Recovery

## Scope

What the system does when something goes wrong: watchdog timers, injected
faults, unexpected resets, brownout, inference timeouts, invalid outputs, safe
states and measured recovery time.

## Questions

- Which faults are detectable, and at what latency?
- Does a watchdog recover the system, and how long does recovery take?
- Can a partially written model or corrupted configuration be detected?
- What is the safe state when inference cannot complete?
- How does recovery affect sensor data continuity?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `watchdog-model` | Simulated watchdog with timeouts, missed kicks and reset-reason handling | Desktop (simulation) |
| `fault-injection` | Inject hangs, bad outputs, NUL/corrupt data and measure detection | Desktop |
| `brownout-recovery` | Supply-droop model and boot-time integrity check | Simulated-hardware |
| `recovery-time` | Measure detection-to-safe-state and detection-to-ready time | Desktop + hardware protocol |

## Measurement notes

Recovery time is measured from fault injection to a defined ready state, with
the definition stated. Simulated results are labelled as such. Hardware results
record the reset cause source and watchdog configuration.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
