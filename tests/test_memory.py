from __future__ import annotations

import numpy as np
import pytest

from mica.memory import (
    ArenaAllocator,
    align_up,
    estimate_parameter_bytes,
    estimate_peak_activation_bytes,
    model_memory_report,
    simulate_sequential_arena,
    tensor_bytes,
)
from mica.nn import TinyCNN


def test_alignment_and_tensor_bytes() -> None:
    assert align_up(9, 4) == 12
    assert align_up(12, 4) == 12
    assert tensor_bytes((1, 1, 8, 8), bytes_per_element=4, alignment=1) == 256
    assert tensor_bytes((1, 1, 3, 3), bytes_per_element=4, alignment=8) == 40
    with pytest.raises(ValueError):
        align_up(1, 0)


def test_parameter_bytes_for_reference_model() -> None:
    model = TinyCNN(seed=0)
    assert estimate_parameter_bytes(model, bits=32) == model.parameter_count() * 4
    assert estimate_parameter_bytes(model, bits=8) == model.parameter_count()


def test_activation_peak_at_least_largest_tensor() -> None:
    model = TinyCNN(seed=0)
    peak = estimate_peak_activation_bytes(model)
    largest = max(
        max(entry["input_bytes"], entry["output_bytes"]) for entry in peak["layers"]
    )
    assert peak["peak_bytes"] >= largest
    assert peak["method"]


def test_arena_reuses_freed_blocks() -> None:
    arena = ArenaAllocator(alignment=4)
    first = arena.allocate("a", 64)
    arena.allocate("b", 32)
    arena.free("a")
    reused = arena.allocate("c", 64)
    assert reused.offset == first.offset
    assert arena.high_water == 96


def test_arena_fragmentation_and_coalescing() -> None:
    arena = ArenaAllocator(capacity=256, alignment=4)
    arena.allocate("a", 64)
    arena.allocate("b", 64)
    arena.allocate("c", 64)
    arena.free("b")
    assert arena.external_fragmentation() > 0
    arena.free("a")
    arena.free("c")
    assert arena.external_fragmentation() == 0
    assert arena.largest_free_block() == 256


def test_arena_out_of_memory_is_explicit() -> None:
    arena = ArenaAllocator(capacity=64, alignment=4)
    arena.allocate("a", 64)
    with pytest.raises(MemoryError):
        arena.allocate("b", 4)
    assert arena.failure_count == 1


def test_sequential_arena_finishes_with_one_live_tensor() -> None:
    model = TinyCNN(seed=0)
    result = simulate_sequential_arena(model, alignment=4)
    assert result["failure_count"] == 0
    assert result["final_live_bytes"] > 0
    assert result["high_water_bytes"] >= result["peak_live_bytes"]


def test_memory_report_is_labelled_as_estimate() -> None:
    report = model_memory_report(TinyCNN(seed=0))
    assert report["parameter_bytes"] > 0
    assert report["activation_peak_bytes"] > 0
    assert "estimate" in report["method"]
