"""A small operator interpreter and a periodic scheduling simulator.

The interpreter is deliberately explicit: an operator registry, a validated
topological operation list, a constant table for weights, and per-operator
timing. It exists so runtime lifecycle and dispatch overhead can be measured on
a real graph instead of described abstractly.

The scheduler is a deterministic simulation of non-preemptive fixed-priority
execution. It is not an RTOS and does not measure a board.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .kernels import conv2d_im2col


@dataclass(frozen=True)
class Operation:
    """One graph node: an operator type, named inputs/outputs and attributes."""

    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, Any] = field(default_factory=dict)


class OperatorRegistry:
    """Map operator type names to callables."""

    def __init__(self) -> None:
        self._operators: dict[str, Callable[..., Any]] = {}

    def register(
        self, op_type: str, function: Callable[..., Any], *, replace: bool = False
    ) -> None:
        if not op_type:
            raise ValueError("op_type must not be empty")
        if op_type in self._operators and not replace:
            raise ValueError(f"operator {op_type!r} is already registered")
        self._operators[op_type] = function

    def resolve(self, op_type: str) -> Callable[..., Any]:
        try:
            return self._operators[op_type]
        except KeyError as error:
            raise KeyError(f"operator {op_type!r} is not registered") from error

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._operators))

    def __len__(self) -> int:
        return len(self._operators)

    def __contains__(self, op_type: object) -> bool:
        return op_type in self._operators


class Interpreter:
    """Execute a validated operation list over named tensors."""

    def __init__(
        self,
        operations: Iterable[Operation],
        registry: OperatorRegistry,
        *,
        input_names: Iterable[str],
        output_names: Iterable[str],
        constants: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.operations = list(operations)
        self.registry = registry
        self.input_names = tuple(input_names)
        self.output_names = tuple(output_names)
        self.constants = dict(constants or {})
        self.invoke_count = 0
        self.last_timings: list[dict[str, Any]] = []
        self._prepared = False
        self._closed = False

    @property
    def is_prepared(self) -> bool:
        return self._prepared

    @property
    def is_closed(self) -> bool:
        return self._closed

    def prepare(self) -> "Interpreter":
        if self._closed:
            raise RuntimeError("interpreter is closed")
        if not self.operations:
            raise ValueError("graph must contain at least one operation")

        available = set(self.input_names) | set(self.constants)
        produced: set[str] = set()
        for operation in self.operations:
            if operation.op_type not in self.registry:
                raise KeyError(
                    f"operation {operation.name!r} uses unregistered operator "
                    f"{operation.op_type!r}"
                )
            missing = [name for name in operation.inputs if name not in available]
            if missing:
                raise ValueError(
                    f"operation {operation.name!r} reads unavailable tensors: {missing}"
                )
            for name in operation.outputs:
                if name in available:
                    raise ValueError(
                        f"tensor {name!r} is produced more than once or shadows an input"
                    )
                available.add(name)
                produced.add(name)

        missing_outputs = [name for name in self.output_names if name not in available]
        if missing_outputs:
            raise ValueError(f"graph outputs are not produced: {missing_outputs}")
        self._prepared = True
        return self

    def invoke(self, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._closed:
            raise RuntimeError("interpreter is closed")
        if not self._prepared:
            raise RuntimeError("prepare() must be called before invoke()")

        missing = [name for name in self.input_names if name not in feeds]
        if missing:
            raise ValueError(f"missing input tensors: {missing}")
        unknown = [name for name in feeds if name not in self.input_names]
        if unknown:
            raise ValueError(f"unknown input tensors: {unknown}")

        values: dict[str, np.ndarray] = dict(self.constants)
        values.update(feeds)
        timings: list[dict[str, Any]] = []
        for operation in self.operations:
            function = self.registry.resolve(operation.op_type)
            arguments = [values[name] for name in operation.inputs]
            started = time.perf_counter_ns()
            result = function(*arguments, **dict(operation.attrs))
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            if len(operation.outputs) == 1:
                values[operation.outputs[0]] = result
            else:
                if not isinstance(result, (tuple, list)):
                    raise TypeError(
                        f"operation {operation.name!r} has multiple outputs but "
                        "returned a single value"
                    )
                if len(result) != len(operation.outputs):
                    raise ValueError(
                        f"operation {operation.name!r} returned {len(result)} values "
                        f"for {len(operation.outputs)} outputs"
                    )
                for name, value in zip(operation.outputs, result):
                    values[name] = value
            timings.append(
                {
                    "name": operation.name,
                    "op_type": operation.op_type,
                    "elapsed_ms": elapsed_ms,
                }
            )

        self.invoke_count += 1
        self.last_timings = timings
        return {name: values[name] for name in self.output_names}

    def reset(self) -> None:
        """Clear per-run state and counters without unloading the graph."""
        if self._closed:
            raise RuntimeError("interpreter is closed")
        self.invoke_count = 0
        self.last_timings = []

    def close(self) -> None:
        self._closed = True
        self._prepared = False
        self.last_timings = []


def reference_registry() -> OperatorRegistry:
    """Registry for the operators used by the reference CNN graph."""

    def conv2d(x, weight, bias, *, padding: int = 0):
        return conv2d_im2col(x, weight, bias, padding=padding)

    def relu(x):
        return np.maximum(x, np.float32(0.0))

    def global_average_pool(x):
        return x.mean(axis=(2, 3))

    def flatten(x):
        return x.reshape(x.shape[0], -1)

    def dense(x, weight, bias):
        return x @ weight.T + bias

    registry = OperatorRegistry()
    registry.register("conv2d", conv2d)
    registry.register("relu", relu)
    registry.register("global_average_pool", global_average_pool)
    registry.register("flatten", flatten)
    registry.register("dense", dense)
    return registry


def reference_cnn_interpreter(model) -> Interpreter:
    """Build an interpreter for the reference CNN from its state dict."""
    state = model.state_dict()
    constants = {
        "conv1.weight": state["layer0.weight"],
        "conv1.bias": state["layer0.bias"],
        "conv2.weight": state["layer2.weight"],
        "conv2.bias": state["layer2.bias"],
        "classifier.weight": state["layer5.weight"],
        "classifier.bias": state["layer5.bias"],
    }
    operations = [
        Operation(
            "conv1",
            "conv2d",
            ("input", "conv1.weight", "conv1.bias"),
            ("conv1_out",),
        ),
        Operation("relu1", "relu", ("conv1_out",), ("relu1_out",)),
        Operation(
            "conv2",
            "conv2d",
            ("relu1_out", "conv2.weight", "conv2.bias"),
            ("conv2_out",),
        ),
        Operation("relu2", "relu", ("conv2_out",), ("relu2_out",)),
        Operation(
            "global_average_pool",
            "global_average_pool",
            ("relu2_out",),
            ("gap_out",),
        ),
        Operation("flatten", "flatten", ("gap_out",), ("flatten_out",)),
        Operation(
            "classifier",
            "dense",
            ("flatten_out", "classifier.weight", "classifier.bias"),
            ("logits",),
        ),
    ]
    return Interpreter(
        operations,
        reference_registry(),
        input_names=("input",),
        output_names=("logits",),
        constants=constants,
    )


@dataclass(frozen=True)
class PeriodicTask:
    """A task released every ``period_ms`` with a bounded execution time."""

    name: str
    period_ms: float
    execution_ms: float
    priority: int = 0


def simulate_periodic(
    tasks: Iterable[PeriodicTask],
    *,
    duration_ms: float,
    scale: float = 1.0,
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate non-preemptive fixed-priority execution.

    A job is released every period, runs to completion, and has an implicit
    deadline equal to its next release. Lower ``priority`` values run first.
    ``scale`` multiplies every execution time; ``jitter`` applies a uniform
    relative perturbation to each job.
    """
    tasks = list(tasks)
    if not tasks:
        raise ValueError("at least one task is required")
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    if scale <= 0:
        raise ValueError("scale must be positive")
    if not 0.0 <= jitter < 1.0:
        raise ValueError("jitter must be in [0, 1)")
    rng = rng or np.random.default_rng(0)

    jobs: list[tuple[float, int, PeriodicTask]] = []
    sequence = 0
    for task in tasks:
        heapq.heappush(jobs, (0.0, sequence, task))
        sequence += 1

    ready: list[tuple[int, int, float, PeriodicTask, float, float]] = []
    next_release = {task.name: float(task.period_ms) for task in tasks}
    clock = 0.0
    misses = 0
    completed = 0
    per_task_misses = {task.name: 0 for task in tasks}
    per_task_completed = {task.name: 0 for task in tasks}
    max_response = 0.0
    response_sum = 0.0
    release_count = 0

    while clock < duration_ms:
        while jobs and jobs[0][0] <= clock:
            release, _, task = heapq.heappop(jobs)
            execution = task.execution_ms * scale
            if jitter:
                execution *= 1.0 + float(rng.uniform(-jitter, jitter))
            heapq.heappush(
                ready,
                (
                    task.priority,
                    sequence,
                    release,
                    task,
                    execution,
                    release + task.period_ms,
                ),
            )
            sequence += 1
            release_count += 1
            next_release[task.name] = release + task.period_ms
            heapq.heappush(jobs, (next_release[task.name], sequence, task))
            sequence += 1

        if not ready:
            if not jobs:
                break
            clock = max(clock, jobs[0][0])
            continue

        _, _, release, task, execution, deadline = heapq.heappop(ready)
        start = max(clock, release)
        completion = start + execution
        response = completion - release
        response_sum += response
        max_response = max(max_response, response)
        if completion > deadline + 1e-9:
            misses += 1
            per_task_misses[task.name] += 1
        completed += 1
        per_task_completed[task.name] += 1
        clock = completion

    utilisation = sum(task.execution_ms * scale / task.period_ms for task in tasks)
    return {
        "utilisation": utilisation,
        "scale": scale,
        "jitter": jitter,
        "duration_ms": duration_ms,
        "released": release_count,
        "completed": completed,
        "unfinished": release_count - completed,
        "deadline_misses": misses,
        "miss_rate": misses / max(1, release_count),
        "max_response_ms": max_response,
        "mean_response_ms": response_sum / max(1, completed),
        "per_task_misses": per_task_misses,
        "per_task_completed": per_task_completed,
    }
