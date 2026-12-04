"""Map the reference graph's operators onto two documented target profiles.

The graph is the one produced by the shared ONNX exporter. Each ONNX operator is
looked up in a profile table that records the target operator and whether it is
directly supported, requires lowering, or has no mapping. The result is a
structural compatibility report, not a claim that a runtime will execute the
model correctly.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.onnx_export import build_tiny_cnn_onnx, graph_summary
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="02-model-graphs",
    slug="operator-compatibility",
    title="Operator compatibility against target profiles",
    description=(
        "Map ONNX operators to TFLite Micro and CMSIS-NN profiles; count "
        "directly supported, lowering-required and unsupported nodes."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    opset = int(config.get("opset", 17))
    profiles = config.get("profiles", {})

    model, metadata = load_reference_model("image-tiny-cnn")
    proto = build_tiny_cnn_onnx(model, opset=opset)
    summary = graph_summary(proto)

    rows: list[dict] = []
    per_profile: dict[str, dict[str, int]] = {}
    for profile_name, mapping in profiles.items():
        counts = {"supported": 0, "lowering": 0, "unsupported": 0}
        for op_type, count in summary["operator_counts"].items():
            entry = mapping.get(op_type)
            if entry is None:
                status = "unsupported"
                mapped = None
            else:
                status = entry["status"]
                mapped = entry["mapped"]
            counts[status] += count
            rows.append(
                {
                    "profile": profile_name,
                    "op_type": op_type,
                    "nodes": count,
                    "mapped": mapped,
                    "status": status,
                }
            )
        per_profile[profile_name] = counts

    profile_names = list(profiles)
    figure = plot_grouped_bars(
        profile_names,
        {
            "supported": [per_profile[name]["supported"] for name in profile_names],
            "lowering": [per_profile[name]["lowering"] for name in profile_names],
            "unsupported": [per_profile[name]["unsupported"] for name in profile_names],
        },
        context.figure_path("operator-coverage.png"),
        title="Node coverage by target profile",
        ylabel="nodes",
    )

    metrics = {
        "nodes": {"value": summary["nodes"], "unit": "nodes", "direction": "neutral"},
        "unique_operators": {
            "value": len(summary["operators"]),
            "unit": "operators",
            "direction": "neutral",
        },
        "profiles": {
            "value": len(profile_names),
            "unit": "profiles",
            "direction": "neutral",
        },
    }
    for name in profile_names:
        counts = per_profile[name]
        prefix = name.replace("-", "_")
        metrics[f"{prefix}_supported_nodes"] = {
            "value": counts["supported"],
            "unit": "nodes",
            "direction": "higher",
        }
        metrics[f"{prefix}_lowering_nodes"] = {
            "value": counts["lowering"],
            "unit": "nodes",
            "direction": "lower",
        }
        metrics[f"{prefix}_unsupported_nodes"] = {
            "value": counts["unsupported"],
            "unit": "nodes",
            "direction": "lower",
        }
        metrics[f"{prefix}_direct_ratio"] = {
            "value": counts["supported"] / max(1, summary["nodes"]),
            "unit": "ratio",
            "direction": "higher",
        }

    notes = [
        "Support tables are pinned to the profiles in config.json; runtime support changes between releases and must be cited per version.",
        "Direct support means the target has a named operator or kernel; lowering means a rewrite or host-side step is required.",
        "A supported operator set does not prove numerical parity, memory fit or acceptable latency. Those are separate experiments.",
        "The graph is static and small; dynamic shapes, quantization parameters and control flow are not represented.",
        "No TensorFlow, TFLite converter or board toolchain was invoked. This is a mapping audit of the ONNX graph.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "opset": opset,
            "operators": summary["operators"],
            "operator_counts": summary["operator_counts"],
            "profiles": profiles,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
