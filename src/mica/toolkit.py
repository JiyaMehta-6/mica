"""Shared tooling: model inspection, memory estimates, analysis and reports.

The functions here are the reusable core behind the `mica` subcommands and the
thin scripts in ``tools/``. They read committed artefacts, compute from explicit
inputs and return plain dictionaries. Nothing here measures a target or modifies
an experiment result.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .benchmarking import summarize_latency_ms
from .deployment import encode_arrays, sha256_hex
from .memory import model_memory_report
from .paths import REPO_ROOT
from .power import (
    battery_life_hours,
    duty_cycle_current,
    energy_mj,
    power_mw,
)
from .reference_models import load_model_file, model_manifest


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_model(path: str | Path) -> dict:
    """Inspect a MICA ``.npz`` model or an ONNX file.

    TFLite is not parsed: doing so faithfully needs the flatbuffer schema. The
    function reports a clear error instead of guessing at the bytes.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        model, architecture, metadata = load_model_file(path)
        state = model.state_dict()
        return {
            "format": "mica-npz",
            "path": path.as_posix(),
            "name": path.stem,
            "file_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
            "parameters": model.parameter_count(),
            "macs": model.macs()["total_macs"],
            "input_shape": list(model.input_shape),
            "output_shape": list(model.output_shape),
            "parameter_bytes_fp32": int(sum(value.size * 4 for value in state.values())),
            "architecture": architecture,
            "metadata": metadata,
            "layers": [
                {
                    "index": index,
                    "name": layer.name,
                    "type": type(layer).__name__,
                    "parameters": layer.parameter_count(),
                    "params": {
                        key: list(value.shape)
                        for key, value in sorted(layer.params.items())
                    },
                }
                for index, layer in enumerate(model.layers)
            ],
        }
    if suffix == ".onnx":
        try:
            import onnx
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "ONNX inspection requires the optional 'onnx' package"
            ) from error

        graph = onnx.load(path.as_posix()).graph
        initializers = list(graph.initializer)
        parameters = int(sum(int(np.prod(item.dims)) for item in initializers))
        parameter_bytes = int(
            sum(
                int(np.prod(item.dims))
                * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(item.data_type)).itemsize
                for item in initializers
            )
        )
        return {
            "format": "onnx",
            "path": path.as_posix(),
            "name": path.stem,
            "file_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
            "parameters": parameters,
            "parameter_bytes": parameter_bytes,
            "initializers": len(initializers),
            "operators": sorted({node.op_type for node in graph.node}),
            "inputs": [
                {
                    "name": value.name,
                    "dims": [int(dim.dim_value) if dim.dim_value else None for dim in value.type.tensor_type.shape.dim],
                }
                for value in graph.input
            ],
            "outputs": [
                {
                    "name": value.name,
                    "dims": [int(dim.dim_value) if dim.dim_value else None for dim in value.type.tensor_type.shape.dim],
                }
                for value in graph.output
            ],
        }
    raise ValueError(
        f"unsupported model format {suffix!r}; MICA inspects .npz and .onnx files"
    )


def memory_estimate(
    model: str | Path,
    *,
    bits: int = 32,
    alignment: int = 4,
) -> dict:
    """Parameter, activation and arena estimates for a model."""
    if bits not in (4, 8, 16, 32):
        raise ValueError("bits must be one of 4, 8, 16, 32")
    path = Path(model) if str(model).endswith(".npz") else None
    if path is not None and path.exists():
        architecture_model, _, _ = load_model_file(path)
        model_object = architecture_model
        source = path.as_posix()
    else:
        from .reference_models import load_reference_model

        model_object, metadata = load_reference_model(str(model))
        source = metadata.get("file", str(model))

    report = model_memory_report(
        model_object, precision_bits=bits, alignment=alignment
    )
    return {
        "source": source,
        "measurement_kind": "estimate",
        **report,
    }


def latency_statistics(
    samples: list[float] | np.ndarray,
    *,
    unit: str = "ms",
) -> dict:
    """Summarise latency samples supplied in ``unit`` (ms, us or ns)."""
    factor_to_ns = {"ms": 1_000_000.0, "us": 1_000.0, "ns": 1.0}
    if unit not in factor_to_ns:
        raise ValueError("unit must be ms, us or ns")
    values = np.asarray(samples, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("at least one sample is required")
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("samples must be finite and non-negative")
    nanoseconds = values * factor_to_ns[unit]
    summary = summarize_latency_ms(nanoseconds)
    summary["p95_ms"] = float(np.percentile(nanoseconds / 1_000_000.0, 95))
    summary["source_unit"] = unit
    return summary


def load_latency_file(path: str | Path) -> tuple[list[float], str]:
    """Read latency samples from JSON, CSV or a result document.

    Supported shapes: a JSON list of numbers, ``{"samples": [...]}``,
    ``{"measurements": [{"latency_ms": ...}, ...]}`` or a CSV with a
    ``latency_ms`` column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"latency file not found: {path}")
    if path.suffix.lower() == ".csv":
        import csv

        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        values = [float(row["latency_ms"]) for row in rows if row.get("latency_ms")]
        return values, "ms"
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, list):
        return [float(value) for value in document], "ms"
    if "samples" in document:
        return [float(value) for value in document["samples"]], "ms"
    measurements = document.get("measurements", [])
    for key, unit in (("latency_ms", "ms"), ("latency_us", "us"), ("latency_ns", "ns")):
        values = [
            float(row[key])
            for row in measurements
            if isinstance(row, dict) and key in row
        ]
        if values:
            return values, unit
    raise ValueError(
        "no latency samples found; expected a list, 'samples' or a latency column"
    )


def power_report(
    *,
    voltage_v: float,
    active_current_ma: float,
    sleep_current_ma: float,
    active_ms: float,
    period_ms: float,
    battery_capacity_mah: float,
    derating: float = 1.0,
    cutoff_fraction: float = 0.0,
) -> dict:
    """Duty-cycle and battery-life estimate from stated constants."""
    average = duty_cycle_current(
        active_current_ma,
        sleep_current_ma,
        active_ms=active_ms,
        period_ms=period_ms,
    )
    active_fraction = active_ms / period_ms
    active_energy = energy_mj(voltage_v, active_current_ma, active_ms)
    sleep_energy = energy_mj(voltage_v, sleep_current_ma, period_ms - active_ms)
    cycle_energy = active_energy + sleep_energy
    life_hours = battery_life_hours(
        battery_capacity_mah,
        average,
        derating=derating,
        cutoff_fraction=cutoff_fraction,
    )
    return {
        "voltage_v": float(voltage_v),
        "active_current_ma": float(active_current_ma),
        "sleep_current_ma": float(sleep_current_ma),
        "active_power_mw": power_mw(voltage_v, active_current_ma),
        "average_current_ma": average,
        "active_fraction": active_fraction,
        "active_energy_mj": active_energy,
        "sleep_energy_mj": sleep_energy,
        "cycle_energy_mj": cycle_energy,
        "battery_capacity_mah": float(battery_capacity_mah),
        "derating": float(derating),
        "battery_life_h": life_hours,
        "battery_life_days": life_hours / 24.0,
        "inferences_per_day": 86_400_000.0 / period_ms if period_ms > 0 else 0.0,
        "measurement_kind": "estimate",
        "method": (
            "constant-current duty-cycle model from supplied voltage, current, "
            "duration and capacity; not a measurement"
        ),
    }


def collect_results(root: str | Path | None = None) -> list[dict]:
    """Collect every committed ``results/latest.json`` below the repository."""
    root = Path(root) if root is not None else REPO_ROOT
    rows = []
    for path in sorted(root.glob("*/experiments/*/results/latest.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        experiment = document.get("experiment", {})
        metrics = document.get("metrics", {})
        rows.append(
            {
                "domain": experiment.get("domain", path.parts[-4]),
                "experiment": experiment.get("name", path.parts[-3]),
                "title": experiment.get("title", ""),
                "kind": experiment.get("kind", "unknown"),
                "run_id": document.get("run_id", ""),
                "timestamp_utc": document.get("timestamp_utc", ""),
                "metrics": {
                    name: metric.get("value")
                    for name, metric in metrics.items()
                },
                "metric_units": {
                    name: metric.get("unit", "") for name, metric in metrics.items()
                },
                "metric_directions": {
                    name: metric.get("direction", "neutral")
                    for name, metric in metrics.items()
                },
            }
        )
    return rows


def build_report(
    rows: list[dict], *, generated_at: str, link_prefix: str = "../"
) -> str:
    """Render a compact Markdown index from collected results.

    ``link_prefix`` is the path from the report's own directory to the
    repository root, so relative links resolve wherever the report is written.
    """
    lines = [
        "# MICA experiment index",
        "",
        "Generated from committed `results/latest.json` files. Do not edit by hand;",
        "regenerate with `python -m mica report`.",
        "",
        f"Generated: {generated_at}",
        f"Experiments: {len(rows)}",
        "",
        "| Domain | Experiments | Kinds |",
        "|---|---:|---|",
    ]
    domains: dict[str, list[dict]] = {}
    for row in rows:
        domains.setdefault(row["domain"], []).append(row)
    for domain in sorted(domains):
        entries = domains[domain]
        kinds = sorted({entry["kind"] for entry in entries})
        lines.append(f"| [{domain}]({link_prefix}{domain}/) | {len(entries)} | {', '.join(kinds)} |")

    for domain in sorted(domains):
        lines.extend(["", f"## {domain}", ""])
        lines.append("| Experiment | Kind | Run | Key metrics |")
        lines.append("|---|---|---|---|")
        for entry in sorted(domains[domain], key=lambda item: item["experiment"]):
            metrics = entry["metrics"]
            units = entry["metric_units"]
            directions = entry["metric_directions"]
            preferred = [
                name
                for name, direction in directions.items()
                if direction != "neutral" and isinstance(metrics[name], (int, float))
            ]
            if not preferred:
                preferred = list(metrics)
            shown = []
            for name in preferred[:5]:
                value = metrics[name]
                if isinstance(value, float):
                    text = f"{value:.4g}"
                else:
                    text = str(value)
                unit = units.get(name, "")
                shown.append(f"`{name}={text}{(' ' + unit) if unit else ''}`")
            lines.append(
                f"| `{entry['experiment']}` | {entry['kind']} | "
                f"`{entry['run_id']}` | {', '.join(shown)} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_report(
    output_dir: str | Path | None = None,
    *,
    root: str | Path | None = None,
    generated_at: str | None = None,
) -> dict:
    """Write JSON, CSV and Markdown indexes and return their paths."""
    from .results import utc_now

    output = Path(output_dir) if output_dir is not None else REPO_ROOT / "benchmarks" / "reports"
    output.mkdir(parents=True, exist_ok=True)
    rows = collect_results(root)
    base = Path(root) if root is not None else REPO_ROOT
    link_prefix = Path(os.path.relpath(base, output)).as_posix().rstrip("/") + "/"
    timestamp = generated_at or utc_now()

    index_path = output / "experiment-index.json"
    index_path.write_text(
        json.dumps(
            {
                "generated_at_utc": timestamp,
                "source": "committed results/latest.json files",
                "experiments": rows,
            },
            indent=2,
            sort_keys=False,
        )
        + "\n",
        encoding="utf-8",
    )

    csv_path = output / "metrics-index.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.writer(handle)
        writer.writerow(
            [
                "domain",
                "experiment",
                "kind",
                "run_id",
                "metric",
                "value",
                "unit",
                "direction",
            ]
        )
        for row in rows:
            for name, value in row["metrics"].items():
                writer.writerow(
                    [
                        row["domain"],
                        row["experiment"],
                        row["kind"],
                        row["run_id"],
                        name,
                        value,
                        row["metric_units"].get(name, ""),
                        row["metric_directions"].get(name, "neutral"),
                    ]
                )

    markdown_path = output / "experiment-index.md"
    markdown_path.write_text(
        build_report(rows, generated_at=timestamp, link_prefix=link_prefix),
        encoding="utf-8",
    )
    return {
        "experiments": len(rows),
        "markdown": markdown_path.as_posix(),
        "json": index_path.as_posix(),
        "csv": csv_path.as_posix(),
    }


def build_model_catalog() -> dict:
    """Catalogue every model listed in the shared reference manifest."""
    manifest = model_manifest()
    entries = {}
    for name, entry in sorted(manifest.get("models", {}).items()):
        path = REPO_ROOT / "shared" / "reference-models" / entry["file"]
        model, _, _ = load_model_file(path)
        state = model.state_dict()
        payload = encode_arrays(state)
        entries[name] = {
            "file": entry["file"],
            "source": "shared/reference-models",
            "input_shape": list(model.input_shape),
            "output_shape": list(model.output_shape),
            "parameters": model.parameter_count(),
            "macs": model.macs()["total_macs"],
            "fp32_payload_bytes": len(payload),
            "int8_weight_bytes": model.parameter_count(),
            "operators": sorted(
                {
                    {
                        "Conv2D": "CONV_2D",
                        "Dense": "FULLY_CONNECTED",
                        "ReLU": "RELU",
                        "GlobalAveragePool": "MEAN",
                    }.get(type(layer).__name__, type(layer).__name__.upper())
                    for layer in model.layers
                }
            ),
            "source_sha256": entry.get("sha256") or _file_sha256(path),
            "canonical_sha256": sha256_hex(payload),
            "test_accuracy": entry.get("test_accuracy"),
            "kind": entry.get("kind"),
        }
    return {
        "catalog_version": "1.0",
        "generator": "python -m mica catalog",
        "note": "Metadata from committed reference-model files; no downloads.",
        "models": entries,
    }


def write_model_catalog(output: str | Path | None = None) -> dict:
    path = (
        Path(output)
        if output is not None
        else REPO_ROOT / "benchmarks" / "models" / "model-catalog.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog = build_model_catalog()
    path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return {"path": path.as_posix(), "models": len(catalog["models"])}
