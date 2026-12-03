"""Result schema, environment capture and persistence.

Every MICA experiment writes two machine-readable artefacts:

``results/latest.json``
    The most recent complete run, including configuration, environment and
    every metric.
``results/runs/<run-id>.json``
    An immutable copy of each run.
``results/metrics.csv``
    A long-format table with one row per scalar metric, convenient for
    plotting and regression checks.

The layout is documented by ``shared/benchmark-schema/result.schema.json``.
Measurement *kind* is recorded explicitly and is one of ``desktop``,
``simulated-hardware`` or ``hardware``. Desktop numbers must never be labelled
as microcontroller measurements.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "1.0"

MEASUREMENT_KINDS = ("desktop", "simulated-hardware", "hardware")

#: Packages whose versions are relevant when interpreting a result. Missing
#: packages are recorded as ``null`` rather than omitted, which makes
#: environment JSON stable across machines.
TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "onnx",
    "onnxruntime",
    "tensorflow",
    "torch",
)

#: A hardware run is not publishable unless these environment fields are set.
HARDWARE_REQUIRED_FIELDS = (
    "board",
    "processor",
    "clock_hz",
    "framework",
    "compiler",
    "optimization",
    "input_shape",
    "iterations",
    "measurement_method",
)

_CSV_FIELDS = (
    "run_id",
    "timestamp_utc",
    "domain",
    "experiment",
    "kind",
    "seed",
    "metric",
    "value",
    "unit",
    "direction",
)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy, dataclass and path values to JSON types."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # ``json`` accepts NaN/Infinity, but they are not valid JSON and break
        # strict consumers. Fail loudly instead of writing invalid output.
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in result: {value!r}")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return str(value)


def package_versions() -> dict[str, str | None]:
    """Return installed versions for :data:`TRACKED_PACKAGES`."""
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def capture_environment(
    kind: str = "desktop",
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture the execution environment for a result document.

    Parameters
    ----------
    kind:
        One of ``desktop``, ``simulated-hardware`` or ``hardware``.
    overrides:
        Additional fields, for example board, clock frequency or compiler
        flags. These override captured values.
    """
    if kind not in MEASUREMENT_KINDS:
        raise ValueError(f"kind must be one of {MEASUREMENT_KINDS}, got {kind!r}")

    environment: dict[str, Any] = {
        "kind": kind,
        "captured_at_utc": utc_now(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
    }
    if kind == "desktop":
        environment["interpretation"] = (
            "Desktop measurement. Not representative of microcontroller "
            "latency, memory or energy."
        )
    elif kind == "simulated-hardware":
        environment["interpretation"] = (
            "Simulated hardware measurement. The model of the target is "
            "documented in the experiment; results are not silicon data."
        )
    else:
        environment["interpretation"] = (
            "Physical hardware measurement. The board, clock, toolchain and "
            "method are recorded below."
        )

    if overrides:
        environment.update(to_jsonable(dict(overrides)))

    if kind == "hardware":
        missing = [field for field in HARDWARE_REQUIRED_FIELDS if field not in environment]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                "hardware results require the following environment fields: " + joined
            )
    return environment


def normalize_metric(value: Any) -> dict[str, Any]:
    """Normalise a metric value to ``{value, unit, direction}``.

    A bare number is accepted for convenience. A mapping must contain
    ``value`` and may contain ``unit`` (default ``""``) and ``direction``
    (``higher``/``lower``/``neutral``).
    """
    if isinstance(value, Mapping):
        if "value" not in value:
            raise ValueError("metric mapping must contain a 'value' key")
        normalized: dict[str, Any] = {"value": to_jsonable(value["value"])}
        normalized["unit"] = str(value.get("unit", ""))
        normalized["direction"] = str(value.get("direction", "neutral"))
    else:
        normalized = {
            "value": to_jsonable(value),
            "unit": "",
            "direction": "neutral",
        }

    if normalized["direction"] not in ("higher", "lower", "neutral"):
        raise ValueError(
            "metric direction must be 'higher', 'lower' or 'neutral', "
            f"got {normalized['direction']!r}"
        )
    if isinstance(normalized["value"], float) and not math.isfinite(normalized["value"]):
        raise ValueError(f"non-finite metric value: {normalized['value']!r}")
    return normalized


def _write_json_atomic(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_metrics_csv(
    path: Path,
    *,
    run_id: str,
    timestamp: str,
    domain: str,
    experiment: str,
    kind: str,
    seed: int | None,
    metrics: Mapping[str, Mapping[str, Any]],
) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        for name, metric in metrics.items():
            value = metric["value"]
            if isinstance(value, bool):
                value = int(value)
            if not isinstance(value, (int, float)):
                # Non-scalar metrics remain in JSON only. CSV is intentionally
                # tidy and numeric so it can be loaded by pandas directly.
                continue
            writer.writerow(
                {
                    "run_id": run_id,
                    "timestamp_utc": timestamp,
                    "domain": domain,
                    "experiment": experiment,
                    "kind": kind,
                    "seed": seed,
                    "metric": name,
                    "value": value,
                    "unit": metric["unit"],
                    "direction": metric["direction"],
                }
            )


def write_result(
    experiment_dir: Path,
    *,
    domain: str,
    experiment: str,
    title: str,
    description: str = "",
    kind: str = "desktop",
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    measurements: Sequence[Mapping[str, Any]] = (),
    notes: Sequence[str] = (),
    artifacts: Sequence[str] = (),
    environment_overrides: Mapping[str, Any] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist one experiment run and return the result document.

    ``experiment_dir`` is the directory containing the experiment's
    ``experiment.py``. Results are written below ``<experiment_dir>/results``
    unless ``results_dir`` is supplied (used by tests and tooling).
    """
    experiment_dir = Path(experiment_dir)
    if not experiment_dir.exists():
        raise FileNotFoundError(f"experiment directory does not exist: {experiment_dir}")

    metrics = dict(metrics or {})
    normalized_metrics = {name: normalize_metric(value) for name, value in metrics.items()}

    timestamp = utc_now()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": timestamp,
        "experiment": {
            "domain": domain,
            "name": experiment,
            "title": title,
            "description": description,
            "kind": kind,
        },
        "seed": seed,
        "config": to_jsonable(dict(config or {})),
        "environment": capture_environment(kind, environment_overrides),
        "metrics": normalized_metrics,
        "measurements": to_jsonable(list(measurements)),
        "artifacts": to_jsonable(list(artifacts)),
        "notes": to_jsonable(list(notes)),
    }

    results_dir = Path(results_dir) if results_dir is not None else experiment_dir / "results"
    _write_json_atomic(results_dir / "latest.json", result)
    _write_json_atomic(results_dir / "runs" / f"{run_id}.json", result)
    _append_metrics_csv(
        results_dir / "metrics.csv",
        run_id=run_id,
        timestamp=timestamp,
        domain=domain,
        experiment=experiment,
        kind=kind,
        seed=seed,
        metrics=normalized_metrics,
    )
    return result


def load_latest(experiment_dir: Path) -> dict[str, Any]:
    """Load ``results/latest.json`` for an experiment directory."""
    path = Path(experiment_dir) / "results" / "latest.json"
    if not path.exists():
        raise FileNotFoundError(f"no result found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    """Return the numeric metrics from a result document."""
    output: dict[str, float] = {}
    for name, metric in result.get("metrics", {}).items():
        value = metric.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            output[str(name)] = float(value)
    return output
