# A/B Slot Rollback under Power Loss and Failed Updates

## Objective

An update that is interrupted, or that boots but fails its self-test, must not
brick the device. This experiment simulates an A/B slot bootloader and checks
one invariant across every scenario: **after any interruption there is still a
bootable, confirmed image**.

The scenarios cover power loss after each written chunk, a failed trial boot,
power loss during confirmation, repeated failed updates and a later recovery
update. The output is a bootable rate, a rollback count, and the final slot and
version for each scenario.

## Background

A/B updates keep two complete image slots. The bootloader runs from immutable
storage and never overwrites the last confirmed slot. An update writes to the
inactive slot:

```text
start update   -> target slot becomes incomplete
write chunks   -> still incomplete until the last chunk commits
last chunk     -> target becomes pending
trial boot     -> self-test runs; success confirms the new slot
failure        -> target becomes invalid; boot the confirmed slot
power loss     -> target stays pending; retry up to a limit, then roll back
```

The state that matters is small and persistent: slot label, state
(empty/incomplete/pending/confirmed/invalid), version and trial attempt count.
This experiment models that state machine, not the flash implementation.

## Method

| Item | Value |
|---|---|
| Slots | A (golden, confirmed) and B (update target) |
| Chunks per write | 8 |
| Power-loss points during write | 9 (0 through 8 chunks) |
| Max interrupted trial boots | 2 |
| Scenarios | 6 |
| Total trials | 22 |
| Seed | 2026 |

Each scenario starts from a fresh golden slot A at version 1 and attempts an
update to version 2 (or later). A trial is counted as bootable if the boot
sequence selects at least one valid image.

## How to run

```bash
python -m mica run deployment-portability-security --experiment rollback
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and one figure.

## Results

Measured 2026-12-06, run `20261206T144055Z-3ba12ac2`, desktop simulation,
Python 3.14.7, NumPy 2.5.5.

| Scenario | Trials | Bootable | Rollbacks | Final slot | Final version |
|---|---:|---:|---:|---|---:|
| Valid update | 1 | 100% | 0 | B | 2 |
| Power loss during write | 9 | 100% | 0 | B | 2 |
| Failed self-test | 2 | 100% | 1 | A | 1 |
| Power loss during confirmation | 3 | 100% | 1 | A | 1 |
| Repeated failed updates | 5 | 100% | 5 | A | 1 |
| Failed, then recovered | 2 | 100% | 1 | B | 3 |

| Metric | Value |
|---|---:|
| Overall bootable fraction | 1.000 |
| Bricked trials | 0 |
| Rollback events | 8 |
| Scenarios with a rollback | 4 / 6 |

Observations:

- **An interrupted write never touches the good image.** For cuts 0 through 7,
  slot B is incomplete and is ignored; the device boots A at version 1. At cut
  8 the image is complete and pending, so the trial boot confirms B at version
  2. All nine outcomes are bootable.
- **A failed self-test rolls back exactly once.** The pending slot is marked
  invalid, the bootloader selects confirmed A and the reboot stays on A v1. The
  bad image is not retried indefinitely.
- **Repeated confirmation losses are bounded.** With a two-trial limit, zero or
  one interruption still ends on B; the second interruption retires B and falls
  back to A. The attempt limit converts an unlucky power-loss streak into a
  deterministic rollback instead of an infinite trial loop.
- **Repeated bad updates cannot erode the good slot.** Five updates to versions
  2–6 each fail their self-test and roll back; after all five the device still
  boots A at version 1. The golden image is never overwritten.
- **Recovery works after a failure.** Once a bad update is discarded, a later
  version-3 update writes to B again and confirms on trial. The final state is
  B v3, so rollback does not permanently prevent future updates.
- **Bootable is a weak success criterion on its own.** A device that always
  boots the old version is available but never updated. The final slot/version
  columns distinguish "recovered" from "stuck"; here both behaviours are
  correct for their scenario, and the recovery case proves progress is
  possible.

## Limitations

- **State-machine simulation, not flash.** No erase/program timing, wear
  levelling, journaling, metadata double-buffering or power-fail detector is
  modelled.
- An interrupted write is assumed to leave the target slot detectably
  incomplete. A real flash device can also leave a partially valid sector,
  which needs a per-image digest or explicit commit record.
- The confirmed slot is assumed immutable and never attacked. Physical
  corruption of the golden image is out of scope.
- The trial limit is a design parameter, not measured. It trades resistance to
  power-loss streaks against retry latency.
- No rollback cost (time, energy, lost inferences) is measured here; the
  recovery-time experiment in Domain 19 covers downtime.
- No anti-rollback interaction is modelled; a version counter would live in
  persistent storage alongside this state machine.
- Six scenarios and 22 trials are a coverage set, not exhaustive fault
  injection over every interleaving.
- Desktop simulation only.

## References

1. Google, *Android A/B Updates* (slot-based update and rollback design).
2. U-Boot, *bootcount and altbootcmd* documentation (trial boot and fallback).
3. MICA [`src/mica/deployment.py`](../../../src/mica/deployment.py) (`ABUpdater`
   state machine).
4. MICA
   [`20-deployment-portability-security/experiments/signed-update`](../signed-update/)
   (why a package is accepted or rejected before any write).
5. MICA [`19-fault-tolerance/experiments/recovery-time`](../../../19-fault-tolerance/experiments/recovery-time/)
   (downtime after a reset).
