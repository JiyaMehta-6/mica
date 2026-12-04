"""Measure interpreter lifecycle cost and dispatch overhead.

The reference CNN is rebuilt as an explicit operation graph: seven nodes, five
operator types, and a constant table for the weights. The experiment compares a
direct ``model.forward`` call with the interpreter's ``invoke`` path, checks that
reset restores a clean state, and exercises the failure modes a runtime must
report clearly (unknown operator, missing input, use before prepare, use after
close).

Timing includes the interpreter's per-operator instrumentation, so it measures
the cost of this Python runtime, not an MCU interpreter.
"""

from __future__ import annotations

import time

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.reference_models import load_reference_model
from mica.runtime import Operation, Interpreter, reference_cnn_interpreter, reference_registry

SPEC = ExperimentSpec(
    domain="07-inference-runtime",
    slug="interpreter-lifecycle",
    title="Interpreter lifecycle and dispatch overhead",
    description=(
        "Build an explicit operation graph for the reference CNN, compare direct "
        "and interpreted invocation, and exercise prepare/reset/close errors."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    samples = int(config.get("samples", 5))
    iterations = int(config.get("iterations", 100))
    warmup = int(config.get("warmup", 10))

    model, metadata = load_reference_model("image-tiny-cnn")
    inputs = [
        context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)
        for _ in range(samples)
    ]
    x = inputs[0]
    direct_outputs = [model.forward(sample, cache=False) for sample in inputs]

    # Build + prepare cost over several fresh interpreters.
    prepare_times = []
    for _ in range(50):
        started = time.perf_counter_ns()
        interpreter = reference_cnn_interpreter(model)
        interpreter.prepare()
        prepare_times.append((time.perf_counter_ns() - started) / 1e6)

    interpreter = reference_cnn_interpreter(model)
    interpreter.prepare()
    first_diff = max(
        float(np.max(np.abs(interpreter.invoke({"input": sample})["logits"] - expected)))
        for sample, expected in zip(inputs, direct_outputs)
    )
    first = interpreter.invoke({"input": x})["logits"]

    interpreter.reset()
    second = interpreter.invoke({"input": x})["logits"]
    reset_diff = float(np.max(np.abs(second - first)))
    reset_invoke_count = interpreter.invoke_count

    direct_ns = measure_latency_ns(
        lambda: model.forward(x, cache=False), iterations=iterations, warmup=warmup
    )
    interpreted_ns = measure_latency_ns(
        lambda: interpreter.invoke({"input": x}), iterations=iterations, warmup=warmup
    )
    direct_ms = summarize_latency_ms(direct_ns)
    interpreted_ms = summarize_latency_ms(interpreted_ns)

    collected: dict[str, list[float]] = {}
    op_types: dict[str, str] = {}
    for _ in range(30):
        interpreter.invoke({"input": x})
        for item in interpreter.last_timings:
            collected.setdefault(item["name"], []).append(item["elapsed_ms"])
            op_types[item["name"]] = item["op_type"]
    per_op = [
        {
            "kind": "operator_timing",
            "name": name,
            "op_type": op_types[name],
            "elapsed_ms": float(np.median(values)),
            "samples": len(values),
        }
        for name, values in collected.items()
    ]
    traced_total = sum(item["elapsed_ms"] for item in per_op)

    # Failure modes.
    errors = []
    unknown_graph = Interpreter(
        [Operation("mystery", "not_registered", ("input",), ("output",))],
        reference_registry(),
        input_names=("input",),
        output_names=("output",),
    )
    try:
        unknown_graph.prepare()
    except KeyError as error:
        errors.append(
            {
                "kind": "error_case",
                "case": "unknown_operator",
                "error": type(error).__name__,
            }
        )

    unprepared = reference_cnn_interpreter(model)
    try:
        unprepared.invoke({"input": x})
    except RuntimeError as error:
        errors.append(
            {
                "kind": "error_case",
                "case": "invoke_before_prepare",
                "error": type(error).__name__,
            }
        )

    try:
        interpreter.invoke({})
    except ValueError as error:
        errors.append(
            {"kind": "error_case", "case": "missing_input", "error": type(error).__name__}
        )

    interpreter.close()
    try:
        interpreter.invoke({"input": x})
    except RuntimeError as error:
        errors.append(
            {
                "kind": "error_case",
                "case": "invoke_after_close",
                "error": type(error).__name__,
            }
        )

    figure = plot_bars(
        [item["name"] for item in per_op],
        [item["elapsed_ms"] for item in per_op],
        context.figure_path("per-operator-time.png"),
        title="Interpreter time per operator (desktop, instrumented)",
        ylabel="elapsed (ms)",
    )

    metrics = {
        "operator_types": {
            "value": len(reference_registry()),
            "unit": "operators",
            "direction": "neutral",
        },
        "graph_operations": {
            "value": len(interpreter.operations),
            "unit": "nodes",
            "direction": "neutral",
        },
        "prepare_p50_ms": {
            "value": float(np.median(prepare_times)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "direct_p50_ms": {
            "value": direct_ms["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "interpreted_p50_ms": {
            "value": interpreted_ms["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "dispatch_overhead_ratio": {
            "value": interpreted_ms["p50_ms"] / direct_ms["p50_ms"],
            "unit": "ratio",
            "direction": "lower",
        },
        "output_max_abs_diff": {
            "value": first_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "reset_max_abs_diff": {
            "value": reset_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "reset_invoke_count": {
            "value": reset_invoke_count,
            "unit": "invocations",
            "direction": "neutral",
        },
        "traced_operator_total_ms": {
            "value": traced_total,
            "unit": "ms (desktop)",
            "direction": "neutral",
        },
        "error_cases_detected": {
            "value": len(errors),
            "unit": "cases",
            "direction": "higher",
        },
    }

    notes = [
        "The interpreter is a Python reference runtime: explicit graph, operator registry, constants and per-node timing.",
        "Timing includes a perf_counter call around every operator, so the dispatch overhead is an upper bound for this implementation.",
        "Direct model.forward uses the same convolution and dense arithmetic; the output difference checks that the graph is equivalent.",
        "prepare() validates operator registration, tensor availability and single assignment before the first invocation.",
        "reset() clears per-run counters and timings; it does not reload weights or reallocate the graph.",
        "close() makes further invocation an error; the object is not reused in this experiment.",
        "Desktop only. No RTOS, interrupt, thread or MCU interpreter was involved.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=per_op + errors,
        artifacts=[figure],
        notes=notes,
        config={
            "samples": samples,
            "iterations": iterations,
            "warmup": warmup,
            "reference_model_sha256": metadata["sha256"],
            "operator_types": list(reference_registry().names),
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
