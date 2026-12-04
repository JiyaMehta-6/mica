from __future__ import annotations

import json

import numpy as np
import pytest

from mica.paths import REPO_ROOT
from mica.reference_models import load_reference_model
from mica.runtime import (
    Interpreter,
    Operation,
    OperatorRegistry,
    PeriodicTask,
    reference_cnn_interpreter,
    reference_registry,
    simulate_periodic,
)

DOMAIN = REPO_ROOT / "07-inference-runtime"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_interpreter_matches_direct_forward_and_resets() -> None:
    model, _ = load_reference_model("image-tiny-cnn")
    x = np.random.default_rng(11).standard_normal((1, 1, 8, 8)).astype(np.float32)
    interpreter = reference_cnn_interpreter(model).prepare()
    interpreted = interpreter.invoke({"input": x})["logits"]
    direct = model.forward(x, cache=False)
    assert np.max(np.abs(interpreted - direct)) == 0.0
    assert interpreter.invoke_count == 1
    interpreter.reset()
    assert interpreter.invoke_count == 0
    assert interpreter.last_timings == []


def test_registry_rejects_duplicate_and_missing_operators() -> None:
    registry = OperatorRegistry()
    registry.register("relu", np.maximum)
    with pytest.raises(ValueError):
        registry.register("relu", np.maximum)
    registry.register("relu", np.maximum, replace=True)
    with pytest.raises(KeyError):
        registry.resolve("mystery")


def test_prepare_validates_tensor_flow() -> None:
    registry = reference_registry()
    operations = [Operation("bad", "relu", ("missing",), ("out",))]
    interpreter = Interpreter(
        operations, registry, input_names=("input",), output_names=("out",)
    )
    with pytest.raises(ValueError):
        interpreter.prepare()

    duplicate = [
        Operation("one", "relu", ("input",), ("same",)),
        Operation("two", "relu", ("input",), ("same",)),
    ]
    with pytest.raises(ValueError):
        Interpreter(
            duplicate, registry, input_names=("input",), output_names=("same",)
        ).prepare()

    with pytest.raises(ValueError):
        Interpreter(
            [Operation("one", "relu", ("input",), ("out",))],
            registry,
            input_names=("input",),
            output_names=("not_produced",),
        ).prepare()


def test_lifecycle_errors_are_specific() -> None:
    model, _ = load_reference_model("image-tiny-cnn")
    interpreter = reference_cnn_interpreter(model)
    with pytest.raises(RuntimeError):
        interpreter.invoke({"input": np.zeros((1, 1, 8, 8), np.float32)})
    interpreter.prepare()
    with pytest.raises(ValueError):
        interpreter.invoke({})
    with pytest.raises(ValueError):
        interpreter.invoke(
            {
                "input": np.zeros((1, 1, 8, 8), np.float32),
                "extra": np.zeros(1, np.float32),
            }
        )
    interpreter.close()
    with pytest.raises(RuntimeError):
        interpreter.invoke({"input": np.zeros((1, 1, 8, 8), np.float32)})


def test_simulator_rejects_invalid_configuration() -> None:
    task = PeriodicTask("only", 10.0, 1.0, priority=1)
    with pytest.raises(ValueError):
        simulate_periodic([], duration_ms=100.0)
    with pytest.raises(ValueError):
        simulate_periodic([task], duration_ms=0.0)
    with pytest.raises(ValueError):
        simulate_periodic([task], duration_ms=100.0, scale=0.0)
    with pytest.raises(ValueError):
        simulate_periodic([task], duration_ms=100.0, jitter=1.0)


def test_simulator_is_deterministic_and_reports_backlog() -> None:
    tasks = [
        PeriodicTask("top", 10.0, 2.0, priority=1),
        PeriodicTask("bottom", 20.0, 6.0, priority=2),
    ]
    first = simulate_periodic(
        tasks, duration_ms=500.0, scale=1.0, rng=np.random.default_rng(5)
    )
    second = simulate_periodic(
        tasks, duration_ms=500.0, scale=1.0, rng=np.random.default_rng(5)
    )
    assert first == second
    overloaded = simulate_periodic(
        tasks, duration_ms=500.0, scale=2.5, rng=np.random.default_rng(5)
    )
    assert overloaded["utilisation"] > 1.0
    assert overloaded["deadline_misses"] > 0
    assert overloaded["unfinished"] == (
        overloaded["released"] - overloaded["completed"]
    )
    assert overloaded["miss_rate"] == pytest.approx(
        overloaded["deadline_misses"] / overloaded["released"]
    )


def test_lifecycle_result_records_equivalence_and_errors() -> None:
    result = load_result("interpreter-lifecycle")
    metrics = result["metrics"]
    assert metrics["operator_types"]["value"] == 5
    assert metrics["graph_operations"]["value"] == 7
    assert metrics["output_max_abs_diff"]["value"] == 0.0
    assert metrics["reset_max_abs_diff"]["value"] == 0.0
    assert metrics["reset_invoke_count"]["value"] == 1
    assert metrics["dispatch_overhead_ratio"]["value"] >= 1.0
    assert metrics["error_cases_detected"]["value"] == 4
    errors = {
        row["case"] for row in result["measurements"] if row["kind"] == "error_case"
    }
    assert errors == {
        "unknown_operator",
        "invoke_before_prepare",
        "missing_input",
        "invoke_after_close",
    }
    timings = [
        row for row in result["measurements"] if row["kind"] == "operator_timing"
    ]
    assert len(timings) == 7
    assert sum(row["elapsed_ms"] for row in timings) == pytest.approx(
        metrics["traced_operator_total_ms"]["value"]
    )


def test_scheduling_result_shows_the_utilisation_cliff() -> None:
    result = load_result("scheduling-deadlines")
    rows = {row["scale"]: row for row in result["measurements"]}
    assert rows[1.0]["deadline_misses"] == 0
    assert rows[1.5]["deadline_misses"] == 0
    assert rows[1.75]["utilisation"] > 1.0
    assert rows[1.75]["deadline_misses"] > 0
    assert rows[2.5]["unfinished"] > 0
    assert rows[2.5]["unfinished"] == (
        rows[2.5]["released"] - rows[2.5]["completed"]
    )
    metrics = result["metrics"]
    assert metrics["max_zero_miss_utilisation"]["value"] == pytest.approx(0.87)
    assert metrics["first_miss_utilisation"]["value"] == pytest.approx(1.015)
    assert metrics["base_utilisation"]["value"] == pytest.approx(0.58)
    assert metrics["total_unfinished"]["value"] > 0
