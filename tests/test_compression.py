from __future__ import annotations

import numpy as np
import pytest

from mica.compression import (
    apply_masks_,
    hidden_unit_importance,
    kmeans_weight_sharing,
    low_rank_approximation,
    model_sparsity,
    prune_mlp_hidden_units,
    prune_weights_,
    sparse_storage_estimate,
)
from mica.nn import TinyCNN, TinyMLP


def test_global_pruning_achieves_requested_sparsity() -> None:
    model = TinyCNN(seed=0)
    result = prune_weights_(model, 0.5, scope="global")
    sparsity = model_sparsity(model)["overall"]
    assert abs(sparsity - 0.5) < 0.01
    assert result.achieved_sparsity == pytest.approx(sparsity)
    assert len(result.masks) == 3


def test_layerwise_pruning_zeros_small_layers_too() -> None:
    model = TinyCNN(seed=1)
    prune_weights_(model, 0.5, scope="layer")
    per_layer = model_sparsity(model)["per_layer"]
    assert all(value >= 0.45 for value in per_layer.values())


def test_masks_can_be_reapplied() -> None:
    model = TinyCNN(seed=2)
    result = prune_weights_(model, 0.75)
    layer_index = next(iter(result.masks))
    model.layers[layer_index].params["weight"] += 1.0
    apply_masks_(model, result.masks)
    assert np.all(model.layers[layer_index].params["weight"][~result.masks[layer_index]] == 0)


def test_sparse_storage_only_wins_at_high_sparsity() -> None:
    model = TinyCNN(seed=3)
    prune_weights_(model, 0.95)
    estimate = sparse_storage_estimate(model)
    assert estimate["compression_ratio"] > 1.0
    assert 0.9 < estimate["sparsity"] < 1.0


def test_kmeans_weight_sharing_reduces_error_with_more_clusters() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(size=500)
    coarse = kmeans_weight_sharing(values, 4, seed=4)
    fine = kmeans_weight_sharing(values, 32, seed=4)
    assert fine["rmse"] < coarse["rmse"]
    assert fine["clusters"] == 32
    assert fine["assignments"].shape == values.shape


def test_low_rank_approximation_improves_with_rank() -> None:
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(16, 8))
    rank2 = low_rank_approximation(matrix, 2)
    rank8 = low_rank_approximation(matrix, 8)
    assert rank8["relative_rmse"] <= rank2["relative_rmse"]
    assert rank8["relative_rmse"] < 1e-6
    assert rank8["factorized_parameters"] == 16 * 8 + 8 * 8


def test_structured_mlp_pruning_shrinks_shapes() -> None:
    model = TinyMLP(hidden=32, seed=6)
    importance = hidden_unit_importance(model)
    keep = np.argsort(importance)[-12:]
    pruned = prune_mlp_hidden_units(model, keep)
    assert pruned.layers[1].out_features == 12
    assert pruned.parameter_count() < model.parameter_count()
    assert pruned.macs()["total_macs"] < model.macs()["total_macs"]
    # Surviving input weights are copied exactly.
    np.testing.assert_array_equal(
        pruned.layers[1].params["weight"], model.layers[1].params["weight"][sorted(keep)]
    )
