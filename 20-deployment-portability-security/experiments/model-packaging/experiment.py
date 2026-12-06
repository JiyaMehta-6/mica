"""Build a versioned model package and check it against device profiles.

The reference CNN is serialised deterministically, hashed and described by a
manifest. The package is then checked against seven device profiles with
different flash, RAM, operator and dtype capabilities:

* flash: manifest plus payload against available flash after reserves;
* RAM: estimated peak activation storage against available RAM;
* operators: the model's operator set must be supported;
* dtype: the package dtype must be supported.

A tamper sweep flips one random byte of the payload many times and confirms the
digest changes every time. The experiment also writes the package and manifest
to `results/artifacts/` so the deployed bytes can be inspected.

This is a `desktop` experiment. Flash and RAM figures come from the manifest
and an activation model; they are not a linker map or a heap watermark.
"""

from __future__ import annotations

import json

import numpy as np

from mica.deployment import (
    build_package,
    check_device,
    decode_arrays,
    package_bytes,
    sha256_hex,
    tamper_byte,
)
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="20-deployment-portability-security",
    slug="model-packaging",
    title="Versioned model package and device compatibility",
    description=(
        "Serialise the reference model deterministically, hash it, check it "
        "against device flash/RAM/operator/dtype profiles, and verify that "
        "single-byte tampering changes the digest."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    name = str(config.get("package_name", "image-tiny-cnn"))
    version = int(config.get("package_version", 1))
    dtype = str(config.get("dtype", "float32"))
    tamper_trials = int(config.get("tamper_trials", 32))
    devices = list(config.get("devices", []))
    if not devices:
        raise ValueError("config must define at least one device profile")
    if tamper_trials < 1:
        raise ValueError("tamper_trials must be >= 1")

    blob, manifest = build_package(
        model, name=name, version=version, dtype=dtype
    )
    package = package_bytes(manifest, blob)
    package_digest = sha256_hex(package)

    roundtrip = decode_arrays(blob)
    state = model.state_dict()
    roundtrip_ok = set(roundtrip) == set(state) and all(
        np.array_equal(roundtrip[key], np.asarray(state[key], dtype=np.float32))
        for key in state
    )

    rows = []
    for device in devices:
        result = check_device(manifest, device)
        rows.append(
            {
                "kind": "device",
                "device": result["device"],
                "compatible": int(result["compatible"]),
                "failed_checks": ",".join(result["failed"]) or "none",
                "flash_required_bytes": result["flash_required_bytes"],
                "flash_available_bytes": result["flash_available_bytes"],
                "flash_fraction": result["flash_required_bytes"]
                / max(result["flash_available_bytes"], 1),
                "ram_required_bytes": result["ram_required_bytes"],
                "ram_available_bytes": result["ram_available_bytes"],
                "ram_fraction": result["ram_required_bytes"]
                / max(result["ram_available_bytes"], 1),
                "operators_ok": int(
                    next(
                        check["passed"]
                        for check in result["checks"]
                        if check["name"] == "operators"
                    )
                ),
                "dtype_ok": int(
                    next(
                        check["passed"]
                        for check in result["checks"]
                        if check["name"] == "dtype"
                    )
                ),
            }
        )

    rng = np.random.default_rng(context.seed)
    positions = rng.integers(0, len(blob), size=tamper_trials)
    tamper_detected = 0
    for position in positions:
        changed = tamper_byte(blob, int(position))
        if sha256_hex(changed) != manifest["model_sha256"]:
            tamper_detected += 1

    compatible = sum(row["compatible"] for row in rows)
    figure = plot_grouped_bars(
        [row["device"] for row in rows],
        {
            "flash used fraction": [row["flash_fraction"] for row in rows],
            "RAM used fraction": [row["ram_fraction"] for row in rows],
        },
        context.figure_path("device-budget-fractions.png"),
        title="Package requirement as a fraction of available budget",
        ylabel="required / available (1.0 = exactly fits)",
        horizontal_line=1.0,
    )

    manifest_path = context.artifact_path("manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    package_path = context.artifact_path("package.mpk")
    package_path.write_bytes(package)

    metrics = {
        "model": {"value": name, "unit": "", "direction": "neutral"},
        "package_version": {
            "value": version,
            "unit": "version",
            "direction": "neutral",
        },
        "dtype": {"value": dtype, "unit": "", "direction": "neutral"},
        "parameters": {
            "value": manifest["parameters"],
            "unit": "parameters",
            "direction": "neutral",
        },
        "macs": {
            "value": manifest["macs"],
            "unit": "MACs",
            "direction": "neutral",
        },
        "model_bytes": {
            "value": manifest["model_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "parameter_bytes": {
            "value": manifest["parameter_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "arena_bytes": {
            "value": manifest["arena_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "manifest_bytes": {
            "value": len(
                json.dumps(
                    manifest, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ),
            "unit": "bytes",
            "direction": "lower",
        },
        "package_bytes": {
            "value": len(package),
            "unit": "bytes",
            "direction": "lower",
        },
        "package_sha256": {
            "value": package_digest,
            "unit": "hex",
            "direction": "neutral",
        },
        "operators": {
            "value": len(manifest["operators"]),
            "unit": "operators",
            "direction": "neutral",
        },
        "devices_checked": {
            "value": len(devices),
            "unit": "devices",
            "direction": "neutral",
        },
        "devices_compatible": {
            "value": compatible,
            "unit": "devices",
            "direction": "higher",
        },
        "devices_rejected": {
            "value": len(devices) - compatible,
            "unit": "devices",
            "direction": "lower",
        },
        "tamper_trials": {
            "value": tamper_trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "tamper_detected_rate": {
            "value": tamper_detected / tamper_trials,
            "unit": "fraction",
            "direction": "higher",
        },
        "roundtrip_ok": {
            "value": int(roundtrip_ok),
            "unit": "boolean",
            "direction": "neutral",
        },
    }

    notes = [
        "Parameters are serialised as sorted little-endian float32 arrays with name, rank and shape headers; the same weights always produce the same bytes.",
        "The manifest records format, version, dtype, shapes, parameter count, MACs, operator set, parameter and arena bytes, payload size and SHA-256 digest.",
        "Activation RAM is the sequential-liveness estimate from mica.memory (max input+output per layer); it excludes allocator metadata and operator workspaces.",
        "Reserved flash and RAM model firmware, bootloader, RTOS and buffers that the model cannot use; they are assumptions per device profile, not measurements.",
        "The operator check uses a small name map (CONV_2D, FULLY_CONNECTED, RELU, MEAN); a real runtime operator registry would be larger.",
        "The int8-only profile rejects a float32 package even though the model was not quantised; it demonstrates a dtype compatibility gate, not an actual int8 deployment.",
        "Single-byte tampering is always detected by the SHA-256 digest because the digest covers the entire payload; a digest catches corruption, not a forged manifest.",
        "The written package.mpk and manifest.json are the exact bytes the checks operate on and can be inspected or re-verified.",
        "No cross-compilation, TFLM conversion, linker map or on-device load was performed.",
        "This is a desktop experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, manifest_path, package_path],
        notes=notes,
        config={
            "package_name": name,
            "package_version": version,
            "dtype": dtype,
            "devices": len(devices),
            "tamper_trials": tamper_trials,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
