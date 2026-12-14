from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mica.cli import main
from mica.paths import REPO_ROOT
from mica.toolkit import (
    build_model_catalog,
    collect_results,
    inspect_model,
    latency_statistics,
    load_latency_file,
    memory_estimate,
    power_report,
    write_model_catalog,
    write_report,
)

MODEL = REPO_ROOT / "shared" / "reference-models" / "image-tiny-cnn.npz"


def test_inspect_reference_model() -> None:
    document = inspect_model(MODEL)
    assert document["format"] == "mica-npz"
    assert document["parameters"] == 1299
    assert document["macs"] == 21619
    assert document["input_shape"] == [1, 1, 8, 8]
    assert document["output_shape"] == [1, 3]
    assert document["file_bytes"] == 7222
    assert document["sha256"] == (
        "c8c0bfc2f6c48024969f4454b86570859936ddc232511720f0d92de43f4b86ff"
    )
    assert [layer["type"] for layer in document["layers"]] == [
        "Conv2D",
        "ReLU",
        "Conv2D",
        "ReLU",
        "GlobalAveragePool",
        "Dense",
    ]
    assert sum(layer["parameters"] for layer in document["layers"]) == 1299


def test_inspect_onnx_and_errors(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    weight = onnx.numpy_helper.from_array(
        np.arange(6, dtype=np.float32).reshape(2, 3), name="w"
    )
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["w"], ["out"])],
        "tiny",
        [onnx.helper.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [2, 3])],
        [onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [2, 3])],
        [weight],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path.as_posix())

    document = inspect_model(path)
    assert document["format"] == "onnx"
    assert document["parameters"] == 6
    assert document["parameter_bytes"] == 24
    assert document["operators"] == ["Identity"]

    with pytest.raises(FileNotFoundError):
        inspect_model(tmp_path / "missing.npz")
    wrong = tmp_path / "model.txt"
    wrong.write_text("not a model", encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_model(wrong)


def test_memory_estimate_by_name_and_path() -> None:
    by_name = memory_estimate("image-tiny-cnn", bits=8)
    assert by_name["parameters"] == 1299
    assert by_name["precision_bits"] == 8
    assert by_name["parameter_bytes"] == 1299
    assert by_name["activation_peak_bytes"] == 576
    assert by_name["arena_high_water_bytes"] >= by_name["activation_peak_bytes"]
    assert by_name["measurement_kind"] == "estimate"

    by_path = memory_estimate(MODEL, bits=32)
    assert by_path["parameter_bytes"] == 5196
    assert by_path["activation_peak_bytes"] == 2304
    assert by_path["source"].endswith("image-tiny-cnn.npz")

    with pytest.raises(ValueError):
        memory_estimate("image-tiny-cnn", bits=7)


def test_latency_statistics_units() -> None:
    milliseconds = [1.0, 2.0, 3.0, 4.0]
    summary = latency_statistics(milliseconds, unit="ms")
    assert summary["count"] == 4
    assert summary["mean_ms"] == pytest.approx(2.5)
    assert summary["p50_ms"] == pytest.approx(2.5)
    assert summary["p95_ms"] == pytest.approx(3.85)
    assert summary["source_unit"] == "ms"

    microseconds = latency_statistics([1000.0, 2000.0, 3000.0], unit="us")
    assert microseconds["mean_ms"] == pytest.approx(2.0)
    nanoseconds = latency_statistics([1_000_000.0, 3_000_000.0], unit="ns")
    assert nanoseconds["mean_ms"] == pytest.approx(2.0)

    with pytest.raises(ValueError):
        latency_statistics([])
    with pytest.raises(ValueError):
        latency_statistics([1.0, -1.0])
    with pytest.raises(ValueError):
        latency_statistics([1.0], unit="s")


def test_load_latency_file_shapes(tmp_path: Path) -> None:
    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps([1.0, 2.0]), encoding="utf-8")
    assert load_latency_file(list_path) == ([1.0, 2.0], "ms")

    samples_path = tmp_path / "samples.json"
    samples_path.write_text(json.dumps({"samples": [3.0]}), encoding="utf-8")
    assert load_latency_file(samples_path) == ([3.0], "ms")

    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps({"measurements": [{"latency_us": 10.0}, {"latency_us": 20.0}]}),
        encoding="utf-8",
    )
    assert load_latency_file(result_path) == ([10.0, 20.0], "us")

    csv_path = tmp_path / "samples.csv"
    csv_path.write_text("latency_ms\n1.5\n2.5\n", encoding="utf-8")
    assert load_latency_file(csv_path) == ([1.5, 2.5], "ms")

    empty_path = tmp_path / "empty.json"
    empty_path.write_text(json.dumps({"nothing": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_latency_file(empty_path)
    with pytest.raises(FileNotFoundError):
        load_latency_file(tmp_path / "missing.json")


def test_power_report_is_explicit() -> None:
    document = power_report(
        voltage_v=3.3,
        active_current_ma=25.0,
        sleep_current_ma=0.02,
        active_ms=20.0,
        period_ms=1000.0,
        battery_capacity_mah=200.0,
        derating=0.85,
    )
    assert document["active_power_mw"] == pytest.approx(82.5)
    assert document["average_current_ma"] == pytest.approx(0.5196)
    assert document["active_fraction"] == pytest.approx(0.02)
    assert document["active_energy_mj"] == pytest.approx(1.65)
    assert document["sleep_energy_mj"] == pytest.approx(0.06468)
    assert document["cycle_energy_mj"] == pytest.approx(1.71468)
    assert document["battery_life_h"] == pytest.approx(327.17475, rel=1e-6)
    assert document["battery_life_days"] == pytest.approx(
        document["battery_life_h"] / 24.0
    )
    assert document["inferences_per_day"] == pytest.approx(86_400.0)
    assert document["measurement_kind"] == "estimate"
    assert "not a measurement" in document["method"]

    with pytest.raises(ValueError):
        power_report(
            voltage_v=3.3,
            active_current_ma=25.0,
            sleep_current_ma=0.02,
            active_ms=2000.0,
            period_ms=1000.0,
            battery_capacity_mah=200.0,
        )


def _write_fake_result(root: Path, domain: str, experiment: str) -> Path:
    path = root / domain / "experiments" / experiment / "results" / "latest.json"
    path.parent.mkdir(parents=True)
    document = {
        "experiment": {
            "domain": domain,
            "name": experiment,
            "title": "Fake experiment",
            "kind": "desktop",
        },
        "run_id": "20260101T000000Z-aaaaaaaa",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "metrics": {
            "accuracy": {
                "value": 0.9,
                "unit": "fraction",
                "direction": "higher",
            },
            "latency_ms": {
                "value": 2.5,
                "unit": "ms",
                "direction": "lower",
            },
        },
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_collect_and_write_report(tmp_path: Path) -> None:
    _write_fake_result(tmp_path, "01-fake", "alpha")
    _write_fake_result(tmp_path, "01-fake", "beta")

    rows = collect_results(tmp_path)
    assert len(rows) == 2
    assert {row["experiment"] for row in rows} == {"alpha", "beta"}
    assert rows[0]["metrics"]["accuracy"] == 0.9
    assert rows[0]["metric_directions"]["accuracy"] == "higher"

    summary = write_report(
        tmp_path / "reports",
        root=tmp_path,
        generated_at="2026-01-01T00:00:00+00:00",
    )
    assert summary["experiments"] == 2
    markdown = Path(summary["markdown"]).read_text(encoding="utf-8")
    assert "MICA experiment index" in markdown
    assert "| [01-fake](../01-fake/) | 2 | desktop |" in markdown
    index = json.loads(Path(summary["json"]).read_text(encoding="utf-8"))
    assert len(index["experiments"]) == 2
    csv_text = Path(summary["csv"]).read_text(encoding="utf-8")
    assert "domain,experiment,kind,run_id,metric,value,unit,direction" in csv_text
    assert "accuracy" in csv_text


def test_model_catalog_matches_reference_model(tmp_path: Path) -> None:
    catalog = build_model_catalog()
    entry = catalog["models"]["image-tiny-cnn"]
    assert entry["parameters"] == 1299
    assert entry["macs"] == 21619
    assert entry["fp32_payload_bytes"] == 5355
    assert entry["int8_weight_bytes"] == 1299
    assert entry["operators"] == ["CONV_2D", "FULLY_CONNECTED", "MEAN", "RELU"]
    assert entry["source_sha256"] == (
        "c8c0bfc2f6c48024969f4454b86570859936ddc232511720f0d92de43f4b86ff"
    )
    assert entry["test_accuracy"] == 1.0

    output = tmp_path / "catalog.json"
    summary = write_model_catalog(output)
    assert summary["models"] == 3
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["models"]["image-tiny-cnn"]["parameters"] == 1299
    assert written["models"]["sensor-mlp"]["parameters"] == 338
    assert written["models"]["audio-mfcc-mlp"]["parameters"] == 8067


def test_cli_tool_subcommands(capsys) -> None:
    assert main(["inspect", MODEL.as_posix()]) == 0
    output = capsys.readouterr().out
    assert "image-tiny-cnn" in output
    assert "parameters: 1299" in output

    assert main(["inspect", "does-not-exist.npz"]) == 2
    assert "error:" in capsys.readouterr().err

    assert main(["estimate", "image-tiny-cnn", "--bits", "8"]) == 0
    output = capsys.readouterr().out
    assert "activation peak:    576 bytes" in output

    with pytest.raises(SystemExit) as exit_info:
        main(["estimate", "image-tiny-cnn", "--bits", "7"])
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err

    assert main(
        [
            "power",
            "--active-current",
            "25",
            "--sleep-current",
            "0.02",
            "--active-ms",
            "20",
            "--period-ms",
            "1000",
            "--battery-mah",
            "200",
            "--json",
        ]
    ) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["average_current_ma"] == pytest.approx(0.5196)
