"""Model compression primitives: pruning, weight sharing and low rank.

All functions operate on MICA's small NumPy models. Compression is evaluated by
the accuracy and numerical error retained at a stated budget, not by sparsity
alone. Random sparsity does not automatically reduce dense kernel time; the
storage estimates make the difference explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .nn.layers import Conv2D, Dense, DepthwiseConv2D, Layer
from .nn.model import Sequential


def weight_layers(model: Sequential) -> list[tuple[int, Layer]]:
    return [
        (index, layer)
        for index, layer in enumerate(model.layers)
        if isinstance(layer, (Conv2D, DepthwiseConv2D, Dense))
    ]


def model_sparsity(model: Sequential) -> dict[str, float]:
    """Fraction of zero weights, over all quantisable weight tensors."""
    total = 0
    zeros = 0
    per_layer = {}
    for index, layer in weight_layers(model):
        weight = layer.params["weight"]
        layer_zeros = int(np.sum(weight == 0))
        layer_total = int(weight.size)
        per_layer[layer.name] = layer_zeros / max(1, layer_total)
        zeros += layer_zeros
        total += layer_total
    return {
        "overall": zeros / max(1, total),
        "nonzero_weights": float(total - zeros),
        "total_weights": float(total),
        "per_layer": per_layer,
    }


@dataclass
class PruningResult:
    threshold: float
    target_sparsity: float
    achieved_sparsity: float
    masks: dict[int, np.ndarray]


def prune_weights_(
    model: Sequential,
    sparsity: float,
    *,
    scope: str = "global",
) -> PruningResult:
    """Magnitude-prune weights in place and return masks.

    ``scope='global'`` uses one threshold across all weights.
    ``scope='layer'`` uses a separate threshold per layer, which avoids
    destroying a small layer when a larger layer dominates the distribution.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    layers = weight_layers(model)
    masks: dict[int, np.ndarray] = {}

    if scope == "global":
        all_weights = np.concatenate(
            [np.abs(layer.params["weight"]).ravel() for _, layer in layers]
        )
        threshold = float(np.quantile(all_weights, sparsity)) if sparsity > 0 else -np.inf
        for index, layer in layers:
            mask = np.abs(layer.params["weight"]) > threshold
            layer.params["weight"] = layer.params["weight"] * mask
            masks[index] = mask
    elif scope == "layer":
        thresholds = []
        for index, layer in layers:
            weight = np.abs(layer.params["weight"]).ravel()
            threshold = float(np.quantile(weight, sparsity)) if sparsity > 0 else -np.inf
            thresholds.append(threshold)
            mask = np.abs(layer.params["weight"]) > threshold
            layer.params["weight"] = layer.params["weight"] * mask
            masks[index] = mask
        threshold = float(np.mean(thresholds))
    else:
        raise ValueError("scope must be 'global' or 'layer'")

    return PruningResult(
        threshold=threshold,
        target_sparsity=sparsity,
        achieved_sparsity=model_sparsity(model)["overall"],
        masks=masks,
    )


def apply_masks_(model: Sequential, masks: dict[int, np.ndarray]) -> None:
    """Re-zero pruned weights (used after every optimiser step)."""
    for index, mask in masks.items():
        layer = model.layers[index]
        layer.params["weight"] = layer.params["weight"] * mask


def sparse_storage_estimate(
    model: Sequential,
    *,
    weight_bits: int = 8,
    index_bits: int = 32,
) -> dict[str, float]:
    """Estimate dense versus sparse storage for the nonzero weights.

    A sparse format stores every nonzero value plus an index. It is a win only
    above a sparsity determined by the bit widths and index coding.
    """
    nonzeros = int(model_sparsity(model)["nonzero_weights"])
    total = int(model_sparsity(model)["total_weights"])
    dense_bytes = (total * weight_bits + 7) // 8
    sparse_bytes = (nonzeros * (weight_bits + index_bits) + 7) // 8
    return {
        "total_weights": total,
        "nonzero_weights": nonzeros,
        "dense_bytes": dense_bytes,
        "sparse_bytes": sparse_bytes,
        "compression_ratio": dense_bytes / max(1, sparse_bytes),
        "sparsity": 1.0 - nonzeros / max(1, total),
    }


def kmeans_weight_sharing(
    values: np.ndarray,
    clusters: int,
    *,
    iterations: int = 50,
    seed: int = 42,
    restarts: int = 3,
) -> dict:
    """Cluster scalar weights with Lloyd's algorithm.

    Initial centres are chosen with k-means++ seeding, and several independent
    restarts are run; the lowest-distortion result wins. This avoids publishing
    a single unlucky local optimum as a property of the codebook size. The
    result supports a codebook + index representation, not a dense tensor.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("values must not be empty")
    if clusters < 1:
        raise ValueError("clusters must be >= 1")
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    clusters = min(clusters, values.size)

    best: dict | None = None
    for restart in range(restarts):
        rng = np.random.default_rng(seed + restart * 7919)

        # k-means++ initialisation.
        centers = [values[rng.integers(values.size)]]
        for _ in range(1, clusters):
            distances = np.min(
                (values[:, None] - np.asarray(centers)[None, :]) ** 2, axis=1
            )
            total = float(distances.sum())
            if total <= 0:
                centers.append(values[rng.integers(values.size)])
            else:
                centers.append(values[rng.choice(values.size, p=distances / total)])
        centers = np.asarray(centers, dtype=np.float64)

        assignments: np.ndarray | None = None
        for _ in range(iterations):
            distances = (values[:, None] - centers[None, :]) ** 2
            new_assignments = np.argmin(distances, axis=1)
            # Recompute centres even when assignments are unchanged on the
            # first pass, so the returned centres match the returned labels.
            for cluster in range(clusters):
                members = values[new_assignments == cluster]
                if members.size:
                    centers[cluster] = float(members.mean())
            if assignments is not None and np.array_equal(new_assignments, assignments):
                break
            assignments = new_assignments

        assert assignments is not None
        reconstructed = centers[assignments]
        error = reconstructed - values
        mse = float(np.mean(error * error))
        if best is None or mse < best["mse"]:
            best = {
                "centers": centers,
                "assignments": assignments,
                "reconstructed": reconstructed,
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "mae": float(np.mean(np.abs(error))),
                "clusters": clusters,
                "code_bits": int(np.ceil(np.log2(max(2, clusters)))),
                "restarts": restarts,
            }
    assert best is not None
    return best


def low_rank_approximation(
    matrix: np.ndarray,
    rank: int,
) -> dict:
    """Truncated SVD approximation of a dense matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-D")
    maximum = min(matrix.shape)
    if not 1 <= rank <= maximum:
        raise ValueError(f"rank must be in [1, {maximum}]")
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    approximation = (u[:, :rank] * singular[:rank]) @ vt[:rank]
    error = approximation - matrix
    return {
        "approximation": approximation,
        "rank": rank,
        "original_parameters": int(matrix.size),
        "factorized_parameters": int(matrix.shape[0] * rank + rank * matrix.shape[1]),
        "relative_rmse": float(
            np.sqrt(np.sum(error * error)) / (np.sqrt(np.sum(matrix * matrix)) + 1e-12)
        ),
        "mae": float(np.mean(np.abs(error))),
        "singular_values": singular,
    }


def prune_mlp_hidden_units(
    model: Sequential,
    keep_indices: Iterable[int],
) -> Sequential:
    """Rebuild a single-hidden-layer MLP with selected hidden units.

    The architecture is the one produced by ``TinyMLP``: Flatten, Dense,
    ReLU, Dense. The function copies the surviving input weights, hidden
    biases and output weight columns into a smaller dense stack, so the result
    has genuinely smaller tensor shapes.
    """
    from .nn.architectures import TinyMLP

    keep = np.asarray(sorted(set(int(index) for index in keep_indices)), dtype=np.int64)
    hidden_layer = model.layers[1]
    classifier = model.layers[3]
    if not isinstance(hidden_layer, Dense) or not isinstance(classifier, Dense):
        raise TypeError("expected a TinyMLP-style model with dense layers at 1 and 3")
    if keep.size == 0:
        raise ValueError("at least one hidden unit must be kept")
    if keep.max() >= hidden_layer.out_features:
        raise ValueError("keep index out of range")

    pruned = TinyMLP(hidden=int(keep.size), seed=0)
    pruned_hidden = pruned.layers[1]
    pruned_classifier = pruned.layers[3]
    pruned_hidden.params["weight"] = hidden_layer.params["weight"][keep].copy()
    pruned_hidden.params["bias"] = hidden_layer.params["bias"][keep].copy()
    pruned_classifier.params["weight"] = classifier.params["weight"][:, keep].copy()
    pruned_classifier.params["bias"] = classifier.params["bias"].copy()
    return pruned


def hidden_unit_importance(model: Sequential) -> np.ndarray:
    """L2 norm of each hidden unit's input weights and outgoing columns."""
    hidden = model.layers[1]
    classifier = model.layers[3]
    incoming = np.linalg.norm(hidden.params["weight"], axis=1)
    outgoing = np.linalg.norm(classifier.params["weight"], axis=0)
    return incoming * outgoing
