from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.registry import DOMAINS, find_domain
from mica.results import (
    capture_environment,
    normalize_metric,
    scalar_metrics,
    to_jsonable,
    write_result,
)


def test_registry_has_twenty_unique_domains() -> None:
    assert len(DOMAINS) == 20
    assert len({domain.number for domain in DOMAINS}) == 20
    assert len({domain.slug for domain in DOMAINS}) == 20
    assert [domain.number for domain in DOMAINS] == [f"{index:02d}" for index in range(1, 21)]
    assert all(domain.status in {"planned", "in-progress", "implemented", "hardware-validated"} for domain in DOMAINS)


def test_find_domain_accepts_number_slug_and_directory() -> None:
    assert find_domain("03").slug == "quantization"
    assert find_domain("quantization").number == "03"
    assert find_domain("03-quantization").slug == "quantization"
    assert find_domain("does-not-exist") is None


def test_normalize_metric_forms() -> None:
    assert normalize_metric(1.5) == {"value": 1.5, "unit": "", "direction": "neutral"}
    assert normalize_metric(
        {"value": 2, "unit": "ms", "direction": "lower"}
    ) == {"value": 2, "unit": "ms", "direction": "lower"}
    with pytest.raises(ValueError):
        normalize_metric({"unit": "ms"})
    with pytest.raises(ValueError):
        normalize_metric({"value": 1, "direction": "sideways"})


def test_to_jsonable_handles_numpy_and_paths(tmp_path: Path) -> None:
    payload = {
        "array": np.arange(3, dtype=np.int32),
        "scalar": np.float32(2.5),
        "path": tmp_path / "file.txt",
        "nested": (np.bool_(True),),
    }
    converted = to_jsonable(payload)
    assert converted["array"] == [0, 1, 2]
    assert converted["scalar"] == 2.5
    assert converted["path"].endswith("file.txt")
    assert converted["nested"] == [True]
    with pytest.raises(ValueError):
        to_jsonable(float("nan"))


def test_hardware_environment_requires_provenance() -> None:
    with pytest.raises(ValueError, match="board"):
        capture_environment("hardware", {})

    complete = capture_environment(
        "hardware",
        {
            "board": "Example board",
            "processor": "Cortex-M4",
            "clock_hz": 64_000_000,
            "framework": "TFLM",
            "compiler": "arm-none-eabi-gcc 13.2",
            "optimization": "-O2",
            "input_shape": [1, 8, 8, 1],
            "iterations": 100,
            "measurement_method": "GPIO toggling",
        },
    )
    assert complete["kind"] == "hardware"
    assert complete["board"] == "Example board"


def test_write_result_persists_json_and_csv(tmp_path: Path) -> None:
    result = write_result(
        tmp_path,
        domain="01-model-architecture",
        experiment="unit-test",
        title="Unit test result",
        description="Checks the persistence contract.",
        config={"alpha": 0.5},
        seed=7,
        metrics={
            "accuracy": {"value": 0.9, "unit": "ratio", "direction": "higher"},
            "latency": 1.25,
        },
        measurements=[{"iteration": 0, "latency_ms": 1.25}],
        notes=["desktop only"],
    )
    latest = json.loads((tmp_path / "results" / "latest.json").read_text(encoding="utf-8"))
    assert latest["run_id"] == result["run_id"]
    assert latest["metrics"]["accuracy"]["direction"] == "higher"
    assert latest["seed"] == 7
    assert (tmp_path / "results" / "runs" / f"{result['run_id']}.json").exists()
    csv_text = (tmp_path / "results" / "metrics.csv").read_text(encoding="utf-8")
    assert csv_text.startswith("run_id,timestamp_utc")
    assert "accuracy" in csv_text
    assert scalar_metrics(latest) == {"accuracy": 0.9, "latency": 1.25}


def test_experiment_main_writes_to_output_override(tmp_path: Path) -> None:
    spec = ExperimentSpec(
        domain="16-functional-testing",
        slug="lifecycle",
        title="Lifecycle test",
        description="Exercises the standard experiment lifecycle.",
    )

    def run(context):
        assert context.seed == 11
        return RunOutput(metrics={"checks": {"value": 3, "unit": "count"}})

    output_dir = tmp_path / "out"
    result = main(
        spec,
        run,
        tmp_path / "experiment.py",
        argv=["--quiet", "--seed", "11", "--output", str(output_dir)],
    )
    assert result["experiment"]["domain"] == "16-functional-testing"
    assert (output_dir / "latest.json").exists()
    assert (output_dir / "metrics.csv").exists()
