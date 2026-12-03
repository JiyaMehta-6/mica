"""Weight sharing and low-rank factorisation of the reference CNN.

Weight sharing replaces each scalar weight with the nearest entry of a small
codebook, turning a dense tensor into a codebook plus indices. The experiment
sweeps codebook sizes per layer and globally, measuring reconstruction error,
task accuracy and estimated storage.

Low-rank factorisation applies a truncated SVD to the second convolution's
reshaped weight matrix and reports the rank at which the factorised parameter
count stops being smaller than the dense matrix.
"""

from __future__ import annotations

import numpy as np

from mica.compression import (
    kmeans_weight_sharing,
    low_rank_approximation,
    model_sparsity,
    weight_layers,
)
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_series
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="04-model-compression",
    slug="weight-sharing",
    title="K-means weight sharing and low-rank factorisation",
    description=(
        "Cluster weights into small codebooks and factorise a convolution "
        "weight matrix with SVD; compare reconstruction error, accuracy and "
        "estimated storage."
    ),
    kind="desktop",
    default_seed=2026,
)


def code_bits(clusters: int) -> int:
    return int(np.ceil(np.log2(max(2, clusters))))


def total_weight_count(model) -> int:
    return int(sum(layer.params["weight"].size for _, layer in weight_layers(model)))


def evaluate(model, x_test: np.ndarray, y_test: np.ndarray) -> float:
    return accuracy(model.predict(x_test), y_test)


def weight_rmse(model, reference) -> float:
    squared = 0.0
    count = 0
    for (_, layer), (_, base_layer) in zip(
        weight_layers(model), weight_layers(reference), strict=True
    ):
        difference = layer.params["weight"] - base_layer.params["weight"]
        squared += float(np.sum(difference * difference))
        count += difference.size
    return float(np.sqrt(squared / max(1, count)))


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model("image-tiny-cnn")

    images, labels = make_synthetic_images(
        n_per_class=int(config.get("n_per_class", 80)), seed=seed
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )
    del x_train, y_train
    baseline = evaluate(model, x_test, y_test)

    layers = weight_layers(model)
    total_weights = total_weight_count(model)
    clusters_list = [int(value) for value in config.get("clusters", [2, 4, 8, 16, 32])]
    measurements: list[dict] = []
    curves: dict[str, dict[str, dict[int, float]]] = {
        "per-layer": {"accuracy": {}, "rmse": {}},
        "global": {"accuracy": {}, "rmse": {}},
    }

    # Reshape once; convolution weights are (out, in, kh, kw) and can be
    # flattened for clustering without changing the reconstruction.
    flattened = {
        index: layer.params["weight"].reshape(-1).astype(np.float64)
        for index, layer in layers
    }
    global_values = np.concatenate([flattened[index] for index, _ in layers])

    for scope in config.get("scopes", ["per-layer", "global"]):
        for clusters in clusters_list:
            candidate = model.copy()

            if scope == "per-layer":
                codebook_bytes = 0
                index_bytes = 0
                for index, layer in layers:
                    values = flattened[index]
                    result = kmeans_weight_sharing(
                        values, clusters, seed=seed, iterations=40
                    )
                    layer.params["weight"] = (
                        result["reconstructed"].reshape(layer.params["weight"].shape)
                    ).astype(np.float32)
                    codebook_bytes += int(result["centers"].size * 4)
                    index_bytes += (values.size * code_bits(clusters) + 7) // 8
            else:
                result = kmeans_weight_sharing(
                    global_values, clusters, seed=seed, iterations=40
                )
                offset = 0
                for index, layer in layers:
                    size = flattened[index].size
                    layer.params["weight"] = (
                        result["reconstructed"][offset : offset + size]
                        .reshape(layer.params["weight"].shape)
                        .astype(np.float32)
                    )
                    offset += size
                codebook_bytes = int(result["centers"].size * 4)
                index_bytes = (total_weights * code_bits(clusters) + 7) // 8

            stored_bytes = codebook_bytes + index_bytes
            task_accuracy = evaluate(candidate, x_test, y_test)
            rmse = weight_rmse(candidate, model)
            measurements.append(
                {
                    "technique": "weight-sharing",
                    "scope": scope,
                    "clusters": clusters,
                    "code_bits_per_weight": code_bits(clusters),
                    "codebook_bytes": codebook_bytes,
                    "index_bytes": index_bytes,
                    "stored_bytes": stored_bytes,
                    "dense_fp32_bytes": total_weights * 4,
                    "dense_int8_bytes": total_weights,
                    "compression_ratio_vs_fp32": total_weights * 4 / max(1, stored_bytes),
                    "weight_rmse": rmse,
                    "test_accuracy": task_accuracy,
                    "accuracy_delta": task_accuracy - baseline,
                }
            )
            curves[scope]["accuracy"][clusters] = task_accuracy
            curves[scope]["rmse"][clusters] = rmse

    # Low-rank study on the second convolution: (16, 8, 3, 3) -> (16, 72).
    rank_config = config.get("low_rank", {})
    target_name = str(rank_config.get("layer", "conv2"))
    target_layer = next(layer for _, layer in layers if layer.name == target_name)
    matrix = target_layer.params["weight"].reshape(target_layer.params["weight"].shape[0], -1)
    ranks = [int(value) for value in rank_config.get("ranks", [1, 2, 4, 8])]
    low_rank_rows: list[dict] = []
    for rank in ranks:
        analysis = low_rank_approximation(matrix, rank)
        low_rank_rows.append(
            {
                "technique": "low-rank",
                "layer": target_name,
                "matrix_shape": list(matrix.shape),
                "rank": rank,
                "original_parameters": analysis["original_parameters"],
                "factorized_parameters": analysis["factorized_parameters"],
                "parameter_ratio": analysis["factorized_parameters"]
                / analysis["original_parameters"],
                "relative_rmse": analysis["relative_rmse"],
                "mae": analysis["mae"],
            }
        )
    measurements.extend(low_rank_rows)

    accuracy_figure = plot_series(
        clusters_list,
        {
            f"{scope}, accuracy": [curves[scope]["accuracy"][c] for c in clusters_list]
            for scope in curves
        },
        context.figure_path("accuracy-vs-codebook.png"),
        title="Accuracy after k-means weight sharing (desktop)",
        xlabel="codebook entries",
        ylabel="test accuracy",
    )
    rmse_figure = plot_series(
        clusters_list,
        {
            f"{scope}, weight RMSE": [curves[scope]["rmse"][c] for c in clusters_list]
            for scope in curves
        },
        context.figure_path("weight-rmse-vs-codebook.png"),
        title="Weight reconstruction error after clustering",
        xlabel="codebook entries",
        ylabel="RMSE",
    )
    low_rank_figure = plot_series(
        [row["rank"] for row in low_rank_rows],
        {
            "relative RMSE": [row["relative_rmse"] for row in low_rank_rows],
            "parameter ratio": [row["parameter_ratio"] for row in low_rank_rows],
        },
        context.figure_path("low-rank-tradeoff.png"),
        title=f"Low-rank SVD of {target_name} weights",
        xlabel="rank",
        ylabel="ratio",
    )

    def minimum_surviving(scope: str) -> int:
        rows = [
            row
            for row in measurements
            if row["technique"] == "weight-sharing"
            and row["scope"] == scope
            and row["test_accuracy"] >= 0.98 * baseline
        ]
        return min((row["clusters"] for row in rows), default=0)

    break_even = [
        row["rank"]
        for row in low_rank_rows
        if row["factorized_parameters"] < row["original_parameters"]
    ]
    metrics = {
        "baseline_accuracy": {
            "value": baseline,
            "unit": "ratio",
            "direction": "higher",
        },
        "per_layer_min_clusters_within_2pct": {
            "value": minimum_surviving("per-layer"),
            "unit": "clusters",
            "direction": "lower",
        },
        "global_min_clusters_within_2pct": {
            "value": minimum_surviving("global"),
            "unit": "clusters",
            "direction": "lower",
        },
        "low_rank_max_break_even_rank": {
            "value": max(break_even, default=0),
            "unit": "rank",
            "direction": "higher",
        },
    }
    for row in measurements:
        if row["technique"] == "weight-sharing":
            key = f"{row['scope'].replace('-', '_')}_{row['clusters']}_clusters"
            metrics[f"{key}_accuracy"] = {
                "value": row["test_accuracy"],
                "unit": "ratio",
                "direction": "higher",
            }
            metrics[f"{key}_stored_bytes"] = {
                "value": row["stored_bytes"],
                "unit": "bytes (estimate)",
                "direction": "lower",
            }
        else:
            metrics[f"low_rank_rank{row['rank']}_relative_rmse"] = {
                "value": row["relative_rmse"],
                "unit": "ratio",
                "direction": "lower",
            }

    notes = [
        "K-means uses k-means++ seeding and Lloyd iterations; a per-layer codebook is independent per weight tensor, a global codebook is shared by all weights.",
        "Storage estimates include FP32 codebook entries plus a ceil(log2(k))-bit index per weight. They exclude alignment, headers and kernel lookup overhead.",
        "Low-rank factorisation is applied to the conv2 weight matrix only; it is a matrix-level study, not a deployed factorised convolution.",
        "Weight sharing changes weight values but not tensor shapes, so dense MAC count is unchanged.",
        "Accuracy need not be monotonic in codebook size: on this task 2 clusters happens to preserve accuracy while 4 does not, and a lower weight RMSE does not guarantee better task accuracy.",
        "The synthetic task is saturated; accuracy is a controlled-task signal, not a generalisation claim.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[accuracy_figure, rmse_figure, low_rank_figure],
        notes=notes,
        config={
            "clusters": clusters_list,
            "scopes": config.get("scopes"),
            "low_rank": rank_config,
            "total_weights": total_weights,
            "reference_model_sha256": metadata["sha256"],
            "sparsity_of_reference": model_sparsity(model)["overall"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
