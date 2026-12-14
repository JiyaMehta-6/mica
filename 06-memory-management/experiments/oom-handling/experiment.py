"""Init-failure and inference-failure paths with a safe-state policy.

A fixed-size tensor-arena runtime, in the spirit of TensorFlow Lite Micro's
MicroInterpreter arena, is simulated with two models: a primary and a smaller
fallback, plus a constant default safe output. Three failure paths are
exercised:

1. **Init failure** — ``AllocateTensors`` cannot fit the model's persistent
   tensors (weights plus I/O buffers) in the arena. The runtime walks the
   chain at init: primary, then fallback, then safe-output-only.
2. **Inference failure** — init succeeded but an invoke exhausts the arena
   mid-schedule. The runtime rolls back the partial allocations and emits no
   partial output.
3. **Safe-state policy** — on failure the runtime returns an error, walks the
   chain ``primary -> smaller model -> default safe output``, engages the
   smaller model after ``failure_threshold`` consecutive primary failures, and
   probes the primary every ``recovery_probe_interval`` successful fallback
   inferences to recover.

The workload deliberately overruns the arena (a co-resident reservation
shrinks the free space), and the invariant "zero invalid outputs emitted" is
checked against a naive baseline that performs no rollback and writes its
output buffer unconditionally.

This is a desktop simulation of firmware behaviour, not silicon. A firmware
implementation is a Phase 3 plan item.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import (
    ArenaAllocator,
    activation_profile,
    align_up,
    estimate_parameter_bytes,
    tensor_bytes,
)
from mica.metrics import accuracy
from mica.nn import TinyCNN, TinyMLP
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="06-memory-management",
    slug="oom-handling",
    title="Tensor-arena init and inference failures with a safe-state policy",
    description=(
        "Simulate a fixed-size tensor-arena runtime: init-time allocation "
        "failure, inference-time scratch failure, and a primary -> smaller "
        "model -> safe-output fallback chain with recovery. Measure capacity "
        "thresholds, switch cost, time-to-recovery and the "
        "zero-invalid-output invariant."
    ),
    kind="desktop",
    default_seed=2026,
)

SOURCE_CODE = {"safe": 0, "fallback": 1, "primary": 2, "stale": -1}


def build_models(seed: int, fallback_hidden: int):
    """Return (primary, fallback) models built deterministically from the seed."""
    primary = TinyCNN(seed=seed)
    fallback = TinyMLP(hidden=fallback_hidden, seed=seed)
    return primary, fallback


def invoke_steps(model, alignment: int, bytes_per_element: int = 4) -> list[int]:
    """Output-tensor sizes allocated during one invoke.

    The final layer writes into the persistent output buffer allocated at init,
    so it needs no invoke-time allocation.
    """
    profile = activation_profile(
        model, bytes_per_element=bytes_per_element, alignment=alignment
    )
    return [int(entry["output_bytes"]) for entry in profile[:-1]]


def run_schedule(
    arena: ArenaAllocator,
    steps: list[int],
    invoke_id: int,
    *,
    rollback: bool,
) -> tuple[bool, int]:
    """Run one invoke's allocation schedule.

    Returns ``(succeeded, rolled_back_bytes)``. On failure the partial
    allocations are freed when ``rollback`` is set (safe-state policy); the
    naive baseline leaves them live, which leaks arena capacity.
    """
    live: list[str] = []
    for index, size in enumerate(steps):
        name = f"invoke{invoke_id}.layer{index}"
        try:
            arena.allocate(name, size)
        except MemoryError:
            partial = sum(arena.allocations[item].size for item in live)
            if rollback:
                for item in reversed(live):
                    arena.free(item)
            return False, partial
        live.append(name)
        if len(live) > 1:
            arena.free(live.pop(0))
    if live:
        arena.free(live.pop(0))
    return True, 0


class SimulatedRuntime:
    """One fixed arena, one resident model, a safe-state chain.

    ``policy="safe"`` implements rollback, the fallback chain, hysteresis and
    recovery probes. ``policy="naive"`` is the baseline: no rollback, no
    fallback, the output buffer is emitted unconditionally.
    """

    def __init__(
        self,
        primary,
        fallback,
        *,
        capacity: int,
        alignment: int,
        bits: int,
        steps_primary: list[int],
        steps_fallback: list[int],
        failure_threshold: int,
        probe_interval: int,
        policy: str,
    ) -> None:
        if policy not in ("safe", "naive"):
            raise ValueError("policy must be 'safe' or 'naive'")
        self.primary = primary
        self.fallback = fallback
        self.bits = bits
        self.steps = {"primary": steps_primary, "fallback": steps_fallback}
        self.failure_threshold = failure_threshold
        self.probe_interval = probe_interval
        self.policy = policy
        self.max_capacity = capacity
        self.reserve_bytes = 0
        self.invoke_id = 0
        self.stage = "safe"
        self.primary_resident = False
        self.fallback_resident = False
        self.consecutive_primary_failures = 0
        self.fallback_successes = 0
        self.counters = {
            "primary_invoke_failures": 0,
            "fallback_engagements": 0,
            "probes": 0,
            "probes_failed": 0,
            "model_bytes_placed": 0,
        }
        self.arena = ArenaAllocator(
            capacity=capacity, alignment=alignment, strategy="first-fit"
        )
        classes = int(primary.output_shape[-1])
        self.safe_output = np.zeros((1, classes), dtype=np.float32)
        self.output_buffer = np.full((1, classes), np.nan, dtype=np.float32)
        self.io_ok = self._alloc_io()
        if not self.io_ok:
            return
        # Init chain: primary first, then the smaller fallback, then safe-only.
        if self._place("primary"):
            self.stage = "primary"
        elif self._place("fallback"):
            self.stage = "fallback"
        else:
            self.stage = "safe"

    # -- arena primitives ---------------------------------------------------

    def _model(self, name: str):
        return self.primary if name == "primary" else self.fallback

    def _weights(self, name: str) -> int:
        return int(estimate_parameter_bytes(self._model(name), bits=self.bits))

    def _alloc(self, name: str, size: int):
        try:
            return self.arena.allocate(name, size)
        except MemoryError:
            return None

    def _alloc_io(self) -> bool:
        if not self._alloc(
            "io.input",
            tensor_bytes(self.primary.input_shape, bytes_per_element=self.bits // 8),
        ):
            return False
        if not self._alloc(
            "io.output",
            tensor_bytes(self.primary.output_shape, bytes_per_element=self.bits // 8),
        ):
            return False
        return True

    def _place(self, target: str) -> bool:
        """Allocate ``target``'s weights; the caller guarantees it is not resident."""
        allocation = self._alloc(f"model.{target}", self._weights(target))
        if allocation is None:
            return False
        if target == "primary":
            self.primary_resident = True
        else:
            self.fallback_resident = True
        self.counters["model_bytes_placed"] += int(allocation.size)
        return True

    def _drop(self, name: str) -> None:
        self.arena.free(f"model.{name}")
        if name == "primary":
            self.primary_resident = False
        else:
            self.fallback_resident = False

    def _resident(self) -> str | None:
        if self.primary_resident:
            return "primary"
        if self.fallback_resident:
            return "fallback"
        return None

    def _swap(self, target: str) -> bool:
        """Make ``target`` the resident model, restoring the old one on failure."""
        current = self._resident()
        if current == target:
            return True
        if current is not None:
            self._drop(current)
        if self._place(target):
            return True
        if current is not None and self._place(current):
            return False
        return False

    def set_pressure(self, reserve_bytes: int) -> None:
        """Shrink the free space by reserving a co-resident block (0 releases)."""
        if reserve_bytes < 0 or reserve_bytes > self.max_capacity:
            raise ValueError("invalid reservation")
        if self.reserve_bytes:
            self.arena.free("pressure")
            self.reserve_bytes = 0
        if reserve_bytes:
            if not self._alloc("pressure", reserve_bytes):
                raise MemoryError("cannot place the co-resident reservation")
            self.reserve_bytes = reserve_bytes

    def effective_capacity(self) -> int:
        return self.max_capacity - self.reserve_bytes

    # -- inference ----------------------------------------------------------

    def infer(self, x: np.ndarray) -> dict:
        before = self.counters["model_bytes_placed"]
        if self.policy == "naive":
            event = self._infer_naive(x)
        else:
            event = self._infer_safe(x)
        event["model_bytes_placed"] = self.counters["model_bytes_placed"] - before
        return event

    def _invoke(self, model_name: str, *, rollback: bool) -> tuple[bool, int]:
        self.invoke_id += 1
        return run_schedule(
            self.arena, self.steps[model_name], self.invoke_id, rollback=rollback
        )

    def _emit(self, model_name: str, x: np.ndarray) -> np.ndarray:
        out = self._model(model_name).forward(x, cache=False)
        self.output_buffer = out
        return out

    def _infer_naive(self, x: np.ndarray) -> dict:
        ok, _ = self._invoke("primary", rollback=False)
        if ok:
            out = self._emit("primary", x)
            return {
                "stage_before": "primary",
                "status": "ok",
                "output_source": "primary",
                "output": out,
                "invoke_failed": 0,
                "rolled_back_bytes": 0,
                "probe": 0,
            }
        self.counters["primary_invoke_failures"] += 1
        # No rollback, no fallback: the buffer still holds the previous output
        # (or NaN garbage before the first success).
        return {
            "stage_before": "primary",
            "status": "failed-stale",
            "output_source": "stale",
            "output": np.array(self.output_buffer, copy=True),
            "invoke_failed": 1,
            "rolled_back_bytes": 0,
            "probe": 0,
        }

    def _safe_event(self, stage_before: str, *, invoke_failed: int, status: str) -> dict:
        return {
            "stage_before": stage_before,
            "status": status,
            "output_source": "safe",
            "output": np.array(self.safe_output, copy=True),
            "invoke_failed": invoke_failed,
            "rolled_back_bytes": 0,
            "probe": 0,
        }

    def _infer_safe(self, x: np.ndarray) -> dict:
        stage_before = self.stage

        if self.stage == "safe":
            return self._safe_event(stage_before, invoke_failed=0, status="safe-only")

        if self.stage == "primary":
            ok, partial = self._invoke("primary", rollback=True)
            if ok:
                out = self._emit("primary", x)
                self.consecutive_primary_failures = 0
                return {
                    "stage_before": stage_before,
                    "status": "ok",
                    "output_source": "primary",
                    "output": out,
                    "invoke_failed": 0,
                    "rolled_back_bytes": 0,
                    "probe": 0,
                }
            self.counters["primary_invoke_failures"] += 1
            self.consecutive_primary_failures += 1
            return self._failed_primary_output(stage_before, x, partial)

        return self._fallback_stage_inference(stage_before, x)

    def _failed_primary_output(self, stage_before: str, x: np.ndarray, partial: int) -> dict:
        """Walk the chain after a failed primary invoke (threshold decides stage)."""
        if not self._swap("fallback"):
            if self.consecutive_primary_failures >= self.failure_threshold:
                self.stage = "safe"
            return self._safe_event(
                stage_before, invoke_failed=1, status="safe-no-fallback"
            )
        ok, _ = self._invoke("fallback", rollback=True)
        if not ok:
            if self.consecutive_primary_failures >= self.failure_threshold:
                self.stage = "safe"
            return self._safe_event(
                stage_before, invoke_failed=1, status="safe-fallback-failed"
            )
        out = self._emit("fallback", x)
        if self.consecutive_primary_failures >= self.failure_threshold:
            # Sustained failure: the fallback becomes the resident stage.
            self.stage = "fallback"
            self.fallback_successes = 1
            self.counters["fallback_engagements"] += 1
            status = "fallback-engaged"
        else:
            # Transient failure: keep the primary as the stage for the next
            # inference, which costs one model swap in each direction.
            if self._swap("primary"):
                status = "transient"
            else:
                self.stage = "fallback"
                self.fallback_successes = 1
                self.counters["fallback_engagements"] += 1
                status = "fallback-engaged"
        return {
            "stage_before": stage_before,
            "status": status,
            "output_source": "fallback",
            "output": out,
            "invoke_failed": 1,
            "rolled_back_bytes": partial,
            "probe": 0,
        }

    def _fallback_stage_inference(self, stage_before: str, x: np.ndarray) -> dict:
        if self.fallback_successes >= self.probe_interval:
            return self._probe_primary(stage_before, x)
        ok, partial = self._invoke("fallback", rollback=True)
        if ok:
            out = self._emit("fallback", x)
            self.fallback_successes += 1
            return {
                "stage_before": stage_before,
                "status": "degraded",
                "output_source": "fallback",
                "output": out,
                "invoke_failed": 0,
                "rolled_back_bytes": 0,
                "probe": 0,
            }
        self.stage = "safe"
        return self._safe_event(
            stage_before, invoke_failed=1, status="safe-fallback-failed"
        )

    def _probe_primary(self, stage_before: str, x: np.ndarray) -> dict:
        """Recovery probe: swap the primary in, try it, restore on failure."""
        self.counters["probes"] += 1
        if self._swap("primary"):
            ok, partial = self._invoke("primary", rollback=True)
            if ok:
                out = self._emit("primary", x)
                self.stage = "primary"
                self.consecutive_primary_failures = 0
                self.fallback_successes = 0
                return {
                    "stage_before": stage_before,
                    "status": "recovered",
                    "output_source": "primary",
                    "output": out,
                    "invoke_failed": 0,
                    "rolled_back_bytes": 0,
                    "probe": 1,
                }
            self.counters["primary_invoke_failures"] += 1
            self._swap("fallback")
        self.counters["probes_failed"] += 1
        self.fallback_successes = 0
        ok, _ = self._invoke("fallback", rollback=True)
        if ok:
            out = self._emit("fallback", x)
            return {
                "stage_before": stage_before,
                "status": "probe-failed",
                "output_source": "fallback",
                "output": out,
                "invoke_failed": 1,
                "rolled_back_bytes": 0,
                "probe": 1,
            }
        self.stage = "safe"
        return self._safe_event(
            stage_before, invoke_failed=1, status="safe-fallback-failed"
        )


def measure_requirements(
    model, steps: list[int], *, alignment: int, bits: int
) -> dict:
    """Measure init bytes and the minimum capacity for one successful invoke.

    The arena is effectively unbounded, so its high-water mark after a full
    successful schedule is the smallest capacity that would have sufficed.
    """
    arena = ArenaAllocator(capacity=1 << 20, alignment=alignment, strategy="first-fit")
    arena.allocate(
        "io.input", tensor_bytes(model.input_shape, bytes_per_element=bits // 8)
    )
    arena.allocate(
        "io.output", tensor_bytes(model.output_shape, bytes_per_element=bits // 8)
    )
    arena.allocate("model", estimate_parameter_bytes(model, bits=bits))
    init_bytes = int(arena.live_bytes())
    ok, _ = run_schedule(arena, steps, 0, rollback=True)
    if not ok:
        raise AssertionError("invoke must succeed in an effectively unbounded arena")
    return {
        "init_bytes": init_bytes,
        "invoke_min_bytes": int(arena.high_water),
        "macs": int(model.macs()["total_macs"]),
        "parameters": int(model.parameter_count()),
    }


def probe_capacity(
    capacity: int, models, steps, *, alignment: int, bits: int
) -> dict:
    """Measure init/invoke success for each model at one arena capacity."""
    primary, fallback = models
    flags: dict[str, int] = {}
    for label, model, model_steps in (
        ("primary", primary, steps["primary"]),
        ("fallback", fallback, steps["fallback"]),
    ):
        arena = ArenaAllocator(
            capacity=capacity, alignment=alignment, strategy="first-fit"
        )
        init_ok = True
        sizes = (
            tensor_bytes(model.input_shape, bytes_per_element=bits // 8),
            tensor_bytes(model.output_shape, bytes_per_element=bits // 8),
            estimate_parameter_bytes(model, bits=bits),
        )
        for index, size in enumerate(sizes):
            try:
                arena.allocate(f"{label}.init{index}", size)
            except MemoryError:
                init_ok = False
                break
        flags[f"{label}_init_ok"] = int(init_ok)
        if init_ok:
            invoke_ok, _ = run_schedule(arena, model_steps, 0, rollback=True)
            flags[f"{label}_inference_ok"] = int(invoke_ok)
        else:
            flags[f"{label}_inference_ok"] = 0
    return flags


def is_valid_output(output: np.ndarray, x: np.ndarray, primary, fallback, safe) -> bool:
    """True when the emitted array equals a legitimate result for this input.

    Legitimate results are the primary output, the fallback output or the
    constant safe output for the *current* input. A stale buffer holding an
    earlier input's result fails this check.
    """
    candidates = (
        primary.forward(x, cache=False),
        fallback.forward(x, cache=False),
        safe,
    )
    for candidate in candidates:
        if output.shape == candidate.shape and np.array_equal(output, candidate):
            return True
    return False


def run(context):
    config = context.config
    seed = context.seed
    alignment = int(config.get("alignment", 8))
    bits = int(config.get("precision_bits", 32))
    failure_threshold = int(config.get("failure_threshold", 2))
    probe_interval = int(config.get("recovery_probe_interval", 4))
    fallback_hidden = int(config.get("fallback_hidden", 8))
    capacities = [int(value) for value in config["arena_capacities_bytes"]]
    phases = config["workload"]["phases"]

    primary, fallback = build_models(seed, fallback_hidden)
    steps = {
        "primary": invoke_steps(primary, alignment, bytes_per_element=bits // 8),
        "fallback": invoke_steps(fallback, alignment, bytes_per_element=bits // 8),
    }
    models = (primary, fallback)

    requirements = {
        "primary": measure_requirements(
            primary, steps["primary"], alignment=alignment, bits=bits
        ),
        "fallback": measure_requirements(
            fallback, steps["fallback"], alignment=alignment, bits=bits
        ),
    }

    total = sum(int(phase["inferences"]) for phase in phases)
    rng = np.random.default_rng(seed)
    inputs = rng.standard_normal((total, 1, 8, 8)).astype(np.float32)
    safe_constant = np.zeros((1, int(primary.output_shape[-1])), dtype=np.float32)

    # --- capacity sweep: where init fails vs where inference fails ----------
    measurements: list[dict] = []
    for capacity in capacities:
        flags = probe_capacity(
            capacity, models, steps, alignment=alignment, bits=bits
        )
        runtime = SimulatedRuntime(
            primary,
            fallback,
            capacity=capacity,
            alignment=alignment,
            bits=bits,
            steps_primary=steps["primary"],
            steps_fallback=steps["fallback"],
            failure_threshold=failure_threshold,
            probe_interval=probe_interval,
            policy="safe",
        )
        init_stage = runtime.stage
        event = runtime.infer(inputs[0:1])
        measurements.append(
            {
                "kind": "capacity-sweep",
                "capacity_bytes": capacity,
                **flags,
                "init_stage": init_stage,
                "first_status": event["status"],
                "first_source": event["output_source"],
                "first_invoke_failed": event["invoke_failed"],
            }
        )

    # --- workload: warmup, deliberate overrun, restored capacity -----------
    max_capacity = max(int(phase["capacity_bytes"]) for phase in phases)
    safe_runtime = SimulatedRuntime(
        primary,
        fallback,
        capacity=max_capacity,
        alignment=alignment,
        bits=bits,
        steps_primary=steps["primary"],
        steps_fallback=steps["fallback"],
        failure_threshold=failure_threshold,
        probe_interval=probe_interval,
        policy="safe",
    )
    naive_runtime = SimulatedRuntime(
        primary,
        fallback,
        capacity=max_capacity,
        alignment=alignment,
        bits=bits,
        steps_primary=steps["primary"],
        steps_fallback=steps["fallback"],
        failure_threshold=failure_threshold,
        probe_interval=probe_interval,
        policy="naive",
    )

    safe_events: list[dict] = []
    naive_events: list[dict] = []
    index = 0
    restored_start: int | None = None
    for phase in phases:
        phase_capacity = int(phase["capacity_bytes"])
        if phase.get("name") == "restored" and restored_start is None:
            restored_start = index
        reservation = max_capacity - phase_capacity
        safe_runtime.set_pressure(reservation)
        naive_runtime.set_pressure(reservation)
        for _ in range(int(phase["inferences"])):
            x = inputs[index : index + 1]
            for runtime, sink in ((safe_runtime, safe_events), (naive_runtime, naive_events)):
                event = runtime.infer(x)
                event["index"] = index
                event["phase"] = phase.get("name", "?")
                event["capacity_bytes"] = phase_capacity
                event["invalid"] = int(
                    not is_valid_output(
                        event.pop("output"), x, primary, fallback, safe_constant
                    )
                )
                sink.append(event)
            index += 1

    engagement = next(
        (event for event in safe_events if event["status"] == "fallback-engaged"),
        None,
    )
    engage_index = engagement["index"] if engagement else total
    failed_before_fallback = sum(
        event["invoke_failed"]
        for event in safe_events
        if event["index"] <= engage_index
    )
    first_primary_after_restore = next(
        (
            event["index"]
            for event in safe_events
            if event["index"] >= (restored_start or 0)
            and event["output_source"] == "primary"
        ),
        total,
    )
    time_to_recovery = first_primary_after_restore - (restored_start or 0)

    io_aligned = tensor_bytes(
        primary.input_shape, bytes_per_element=bits // 8, alignment=alignment
    ) + tensor_bytes(
        primary.output_shape, bytes_per_element=bits // 8, alignment=alignment
    )
    primary_weights_aligned = requirements["primary"]["init_bytes"] - io_aligned

    def expected_live(runtime: SimulatedRuntime) -> int:
        resident = runtime._resident()
        if resident is None:
            return io_aligned
        return io_aligned + align_up(runtime._weights(resident), alignment)

    safe_leak = safe_runtime.arena.live_bytes() - expected_live(safe_runtime)
    naive_leak = naive_runtime.arena.live_bytes() - expected_live(naive_runtime)

    primary_predictions = primary.forward(inputs, cache=False).argmax(axis=1)
    fallback_predictions = fallback.forward(inputs, cache=False).argmax(axis=1)
    agreement = accuracy(fallback_predictions, primary_predictions)

    for event in safe_events:
        measurements.append(
            {"kind": "workload", "runtime": "safe", **_row(event)}
        )
    for event in naive_events:
        measurements.append(
            {"kind": "workload", "runtime": "naive", **_row(event)}
        )

    # --- figures -----------------------------------------------------------
    init_series = [row["primary_init_ok"] for row in measurements if row["kind"] == "capacity-sweep"]
    primary_inference = [
        row["primary_inference_ok"] for row in measurements if row["kind"] == "capacity-sweep"
    ]
    fallback_inference = [
        row["fallback_inference_ok"] for row in measurements if row["kind"] == "capacity-sweep"
    ]
    zones_figure = plot_series(
        [float(value) for value in capacities],
        {
            "primary init succeeded": init_series,
            "primary inference succeeded": primary_inference,
            "fallback inference succeeded": fallback_inference,
        },
        context.figure_path("capacity-zones.png"),
        title="Init and inference success by arena capacity",
        xlabel="arena capacity (bytes)",
        ylabel="succeeded (1) / failed (0)",
    )
    timeline_figure = plot_series(
        [event["index"] for event in safe_events],
        {
            "output source (safe=0, fallback=1, primary=2)": [
                SOURCE_CODE[event["output_source"]] for event in safe_events
            ],
            "safe runtime invoke failed": [
                event["invoke_failed"] for event in safe_events
            ],
            "naive output invalid": [event["invalid"] for event in naive_events],
        },
        context.figure_path("workload-timeline.png"),
        title="Safe-state workload: overrun and recovery",
        xlabel="inference index",
        ylabel="code (0/1, source 0-2)",
    )

    # --- metrics -----------------------------------------------------------
    primary_req = requirements["primary"]
    fallback_req = requirements["fallback"]
    engagement_bytes = engagement["model_bytes_placed"] if engagement else 0
    metrics = {
        "init_failure_threshold_bytes": {
            "value": primary_req["init_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "inference_failure_threshold_bytes": {
            "value": primary_req["invoke_min_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "fallback_init_threshold_bytes": {
            "value": fallback_req["init_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "fallback_inference_threshold_bytes": {
            "value": fallback_req["invoke_min_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "failed_inferences_before_fallback": {
            "value": int(failed_before_fallback),
            "unit": "count",
            "direction": "lower",
        },
        "fallback_switch_extra_bytes": {
            "value": int(engagement_bytes),
            "unit": "bytes",
            "direction": "lower",
        },
        "fallback_switch_net_bytes": {
            "value": int(engagement_bytes - primary_weights_aligned),
            "unit": "bytes",
            "direction": "neutral",
        },
        "primary_inference_macs": {
            "value": primary_req["macs"],
            "unit": "macs",
            "direction": "lower",
        },
        "fallback_inference_macs": {
            "value": fallback_req["macs"],
            "unit": "macs",
            "direction": "lower",
        },
        "fallback_latency_delta_macs": {
            "value": int(fallback_req["macs"] - primary_req["macs"]),
            "unit": "macs",
            "direction": "neutral",
        },
        "time_to_recovery_inferences": {
            "value": int(time_to_recovery),
            "unit": "inferences",
            "direction": "lower",
        },
        "invalid_outputs_emitted": {
            "value": int(sum(event["invalid"] for event in safe_events)),
            "unit": "count",
            "direction": "lower",
        },
        "naive_invalid_outputs_emitted": {
            "value": int(sum(event["invalid"] for event in naive_events)),
            "unit": "count",
            "direction": "lower",
        },
        "safe_arena_leak_bytes": {
            "value": int(safe_leak),
            "unit": "bytes",
            "direction": "lower",
        },
        "naive_arena_leak_bytes": {
            "value": int(naive_leak),
            "unit": "bytes",
            "direction": "lower",
        },
        "primary_invoke_failures": {
            "value": int(safe_runtime.counters["primary_invoke_failures"]),
            "unit": "count",
            "direction": "lower",
        },
        "recovery_probes": {
            "value": int(safe_runtime.counters["probes"]),
            "unit": "count",
            "direction": "neutral",
        },
        "recovery_probes_failed": {
            "value": int(safe_runtime.counters["probes_failed"]),
            "unit": "count",
            "direction": "lower",
        },
        "fallback_agreement_with_primary": {
            "value": float(agreement),
            "unit": "ratio",
            "direction": "higher",
        },
    }

    notes = [
        "Desktop simulation of firmware behaviour: no MCU, no linker map and no SRAM watermark; measurement kind is 'desktop'.",
        "A firmware implementation of this safe-state policy is a Phase 3 plan item for this repository.",
        "Arena accounting: weights are assumed arena-resident (loaded or decrypted into SRAM); a flash-resident-weights build needs only the I/O buffers at init, which would lower the init threshold.",
        "Invoke scratch is the sequential-liveness schedule replayed through the arena allocator; the persistent input tensor is counted once, at init.",
        "Safe-state policy: on failure the runtime rolls back the partial invoke (never emitting a partial output), walks the chain primary -> smaller model -> default safe output, engages the smaller model after N consecutive primary failures, and probes the primary every M successful fallback inferences.",
        "The naive baseline performs no rollback and emits its output buffer unconditionally; its invalid outputs and arena leak are measured by running it on the same workload, not assumed.",
        "Both models are seed-initialised reference architectures, not trained; fallback agreement measures architectural consistency on the synthetic workload, not task accuracy.",
        "Latency is expressed in MACs of the simulated model, never in wall-clock time or cycles.",
        "The overrun phase reserves a co-resident block inside the same arena, which is how the available capacity shrinks without reconstructing the runtime.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[zones_figure, timeline_figure],
        notes=notes,
        config={
            "alignment": alignment,
            "precision_bits": bits,
            "fallback_hidden": fallback_hidden,
            "failure_threshold": failure_threshold,
            "recovery_probe_interval": probe_interval,
            "arena_capacities_bytes": capacities,
            "workload": {"phases": phases},
            "measured_requirements": requirements,
        },
    )


def _row(event: dict) -> dict:
    return {
        key: value
        for key, value in event.items()
        if key not in ("output",)
    }


if __name__ == "__main__":
    main(SPEC, run, __file__)
