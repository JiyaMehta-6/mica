"""A/B slot rollback under power loss and failed trial boots.

The device starts on a confirmed slot A (version 1). An update to version 2 is
written to slot B in chunks. The experiment simulates:

* power loss after every possible number of written chunks;
* a write that completes but fails its trial self-test;
* power loss during trial confirmation, zero to ``max_trial_boots`` times;
* five consecutive failed updates;
* a failed update followed by a successful recovery update.

The invariant under test is that the device is bootable after every scenario.
The bootloader never overwrites the confirmed slot, so a failed or incomplete
new image falls back to the last known-good version. The experiment reports
bootable rate, rollback count and the final boot slot and version.

This is a `desktop` simulation of a state machine. No flash, bootloader or
power-fail circuit was exercised.
"""

from __future__ import annotations

from mica.deployment import ABUpdater
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_grouped_bars

SPEC = ExperimentSpec(
    domain="20-deployment-portability-security",
    slug="rollback",
    title="A/B slot rollback under power loss and failed updates",
    description=(
        "Simulate power loss during write and trial confirmation, failed "
        "self-tests and repeated bad updates; verify the device always falls "
        "back to a confirmed slot."
    ),
    kind="desktop",
    default_seed=2026,
)


def _new_system(chunks: int, max_trial_boots: int, golden_version: int) -> ABUpdater:
    system = ABUpdater(chunks=chunks, max_trial_boots=max_trial_boots)
    system.slots["A"].version = int(golden_version)
    return system


def _record(system: ABUpdater, boot, rollbacks_before: int) -> dict:
    return {
        "bootable": bool(boot["bootable"]),
        "event": boot["event"],
        "boot": boot["boot"],
        "version": int(boot["version"]),
        "rollbacks": int(system.status["rollbacks"] - rollbacks_before),
    }


def _aggregate(scenario: str, trials: list[dict]) -> dict:
    bootable = sum(1 for trial in trials if trial["bootable"])
    final = trials[-1]
    return {
        "kind": "rollback_scenario",
        "scenario": scenario,
        "trials": len(trials),
        "bootable_trials": bootable,
        "bootable_rate": bootable / len(trials),
        "bricked_trials": len(trials) - bootable,
        "rollbacks_total": sum(trial["rollbacks"] for trial in trials),
        "rollbacks_per_trial": sum(trial["rollbacks"] for trial in trials)
        / len(trials),
        "final_boot": final["boot"] or "none",
        "final_version": final["version"],
        "last_event": final["event"],
    }


def run(context):
    config = context.config
    chunks = int(config.get("chunks", 8))
    max_trial_boots = int(config.get("max_trial_boots", 2))
    repeated_attempts = int(config.get("repeated_attempts", 5))
    golden_version = int(config.get("golden_version", 1))
    update_version = int(config.get("update_version", 2))
    recovery_version = int(config.get("recovery_version", 3))
    if chunks < 1 or max_trial_boots < 1 or repeated_attempts < 1:
        raise ValueError("chunks, max_trial_boots and repeated_attempts must be >= 1")
    if not (golden_version < update_version < recovery_version):
        raise ValueError("expected golden < update < recovery versions")

    scenarios: list[dict] = []

    # 1. Valid update: completes and confirms.
    trials = []
    for _ in range(1):
        system = _new_system(chunks, max_trial_boots, golden_version)
        before = system.status["rollbacks"]
        system.begin_update(update_version)
        system.write_all()
        boot = system.boot(self_test_passes=True)
        trials.append(_record(system, boot, before))
    scenarios.append(_aggregate("valid_update", trials))

    # 2. Power loss after every possible number of written chunks.
    trials = []
    for cut in range(chunks + 1):
        system = _new_system(chunks, max_trial_boots, golden_version)
        before = system.status["rollbacks"]
        system.begin_update(update_version)
        system.write_all(cut)
        boot = system.boot(self_test_passes=True)
        trials.append(_record(system, boot, before))
    scenarios.append(_aggregate("power_loss_during_write", trials))

    # 3. Write completes but the new image fails its trial self-test.
    trials = []
    system = _new_system(chunks, max_trial_boots, golden_version)
    before = system.status["rollbacks"]
    system.begin_update(update_version)
    system.write_all()
    failed = system.boot(self_test_passes=False)
    reboot = system.boot(self_test_passes=True)
    trials.append(_record(system, failed, before))
    before = system.status["rollbacks"]
    trials.append(_record(system, reboot, before))
    scenarios.append(_aggregate("failed_self_test", trials))

    # 4. Power loss during trial confirmation, then a clean boot.
    trials = []
    for losses in range(max_trial_boots + 1):
        system = _new_system(chunks, max_trial_boots, golden_version)
        before = system.status["rollbacks"]
        system.begin_update(update_version)
        system.write_all()
        for _ in range(losses):
            system.interrupted_trial()
        boot = system.boot(self_test_passes=True)
        trials.append(_record(system, boot, before))
    scenarios.append(_aggregate("power_loss_during_confirm", trials))

    # 5. Repeated failed updates: the device must stay on the golden slot.
    trials = []
    system = _new_system(chunks, max_trial_boots, golden_version)
    for offset in range(repeated_attempts):
        before = system.status["rollbacks"]
        system.begin_update(update_version + offset)
        system.write_all()
        boot = system.boot(self_test_passes=False)
        trials.append(_record(system, boot, before))
    scenarios.append(_aggregate("repeated_failed_updates", trials))

    # 6. A failed update followed by a successful recovery update.
    trials = []
    system = _new_system(chunks, max_trial_boots, golden_version)
    before = system.status["rollbacks"]
    system.begin_update(update_version)
    system.write_all()
    trials.append(_record(system, system.boot(self_test_passes=False), before))
    before = system.status["rollbacks"]
    system.begin_update(recovery_version)
    system.write_all()
    trials.append(_record(system, system.boot(self_test_passes=True), before))
    scenarios.append(_aggregate("failed_then_recovered", trials))

    total_trials = sum(scenario["trials"] for scenario in scenarios)
    bootable_trials = sum(scenario["bootable_trials"] for scenario in scenarios)
    rollbacks = sum(scenario["rollbacks_total"] for scenario in scenarios)
    rollback_scenarios = sum(
        1 for scenario in scenarios if scenario["rollbacks_total"] > 0
    )

    labels = [scenario["scenario"] for scenario in scenarios]
    figure = plot_grouped_bars(
        labels,
        {
            "bootable rate": [scenario["bootable_rate"] for scenario in scenarios],
            "rollbacks per trial": [
                scenario["rollbacks_per_trial"] for scenario in scenarios
            ],
        },
        context.figure_path("rollback-outcomes.png"),
        title="Bootability and rollback rate by scenario",
        ylabel="fraction (1.0 = one per trial)",
    )

    metrics = {
        "chunks": {"value": chunks, "unit": "chunks", "direction": "neutral"},
        "max_trial_boots": {
            "value": max_trial_boots,
            "unit": "boots",
            "direction": "neutral",
        },
        "power_loss_points": {
            "value": chunks + 1,
            "unit": "points",
            "direction": "neutral",
        },
        "scenarios": {
            "value": len(scenarios),
            "unit": "scenarios",
            "direction": "neutral",
        },
        "total_trials": {
            "value": total_trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "bootable_fraction": {
            "value": bootable_trials / total_trials,
            "unit": "fraction",
            "direction": "higher",
        },
        "bricked_trials": {
            "value": total_trials - bootable_trials,
            "unit": "trials",
            "direction": "lower",
        },
        "rollback_events": {
            "value": rollbacks,
            "unit": "events",
            "direction": "neutral",
        },
        "scenarios_with_rollback": {
            "value": rollback_scenarios,
            "unit": "scenarios",
            "direction": "neutral",
        },
        "failed_self_test_final_version": {
            "value": next(
                scenario["final_version"]
                for scenario in scenarios
                if scenario["scenario"] == "failed_self_test"
            ),
            "unit": "version",
            "direction": "neutral",
        },
        "recovery_final_version": {
            "value": next(
                scenario["final_version"]
                for scenario in scenarios
                if scenario["scenario"] == "failed_then_recovered"
            ),
            "unit": "version",
            "direction": "neutral",
        },
        "repeated_failed_final_version": {
            "value": next(
                scenario["final_version"]
                for scenario in scenarios
                if scenario["scenario"] == "repeated_failed_updates"
            ),
            "unit": "version",
            "direction": "neutral",
        },
    }

    notes = [
        "Slot A starts confirmed at the golden version; slot B starts empty and is the update target.",
        "An update writes to the inactive slot in chunks; begin_update marks it incomplete and only the final chunk marks it pending.",
        "A pending slot gets trial boots. A successful self-test confirms it; an explicit failure makes it invalid and rolls back to the newest confirmed slot.",
        "Power loss during trial increments the pending slot's attempt counter. After max_trial_boots interrupted trials it is retired and the confirmed slot is used.",
        "The bootloader never overwrites a confirmed slot, so at least one bootable confirmed image always remains.",
        "power_loss_during_write includes the zero-chunk and full-chunk cases; a full write without a trial boot leaves the image pending and it is tried on the next boot.",
        "repeated_failed_updates reuses slot B after every failure; the version increases but the device stays on slot A.",
        "No flash erase/program timing, wear, journaling, metadata double-buffering or hardware power-fail detector is modelled.",
        "An interrupted flash write is assumed to leave the target slot detectable as incomplete rather than silently corrupting the confirmed slot.",
        "This is a desktop simulation.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=scenarios,
        artifacts=[figure],
        notes=notes,
        config={
            "chunks": chunks,
            "max_trial_boots": max_trial_boots,
            "repeated_attempts": repeated_attempts,
            "golden_version": golden_version,
            "update_version": update_version,
            "recovery_version": recovery_version,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
