"""Memory accounting and a deterministic tensor-arena simulator.

These are **models**, not measurements of a target. They exist to make budgets
and allocator behaviour inspectable:

- tensor sizes follow row-major layout, dtype size and alignment;
- activation peaks assume sequential inference and immediate release of an
  input tensor after the consuming layer;
- the arena allocator is a first-fit/best-fit simulation with coalescing.

A result produced with this module must be labelled ``estimated_*`` or
``simulated_*``. It is never a substitute for a heap watermark or linker map.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .nn.model import Sequential


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment`` (power of two not required)."""
    if alignment < 1:
        raise ValueError("alignment must be >= 1")
    return ((value + alignment - 1) // alignment) * alignment


def tensor_bytes(
    shape: tuple[int, ...],
    *,
    bytes_per_element: int = 4,
    alignment: int = 1,
) -> int:
    """Bytes for a dense tensor, optionally aligned."""
    if bytes_per_element < 1:
        raise ValueError("bytes_per_element must be >= 1")
    elements = int(np.prod(shape))
    return align_up(elements * bytes_per_element, alignment)


def estimate_parameter_bytes(model: Sequential, *, bits: int = 32) -> int:
    """Storage for all parameters at a given precision, without metadata."""
    if bits not in (4, 8, 16, 32):
        raise ValueError("bits must be one of 4, 8, 16, 32")
    total_bits = model.parameter_count() * bits
    return (total_bits + 7) // 8


def activation_profile(
    model: Sequential,
    input_shape: tuple[int, ...] | None = None,
    *,
    bytes_per_element: int = 4,
    alignment: int = 4,
) -> list[dict]:
    """Return per-layer input/output shapes and aligned byte sizes."""
    shape = tuple(input_shape or model.input_shape)
    profile = []
    for index, layer in enumerate(model.layers):
        output = layer.output_shape(shape)
        input_bytes = tensor_bytes(shape, bytes_per_element=bytes_per_element, alignment=alignment)
        output_bytes = tensor_bytes(output, bytes_per_element=bytes_per_element, alignment=alignment)
        profile.append(
            {
                "index": index,
                "layer": layer.name,
                "input_shape": list(shape),
                "output_shape": list(output),
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
                "parameters": layer.parameter_count(),
            }
        )
        shape = output
    return profile


def estimate_peak_activation_bytes(
    model: Sequential,
    input_shape: tuple[int, ...] | None = None,
    *,
    bytes_per_element: int = 4,
    alignment: int = 4,
) -> dict:
    """Estimate peak activation storage for sequential inference.

    At each layer the input and output coexist. The peak is the maximum of
    ``input_bytes + output_bytes``. This ignores allocator metadata and any
    runtime temporaries (im2col buffers, kernel workspaces), which the result
    explicitly does not include.
    """
    profile = activation_profile(
        model,
        input_shape,
        bytes_per_element=bytes_per_element,
        alignment=alignment,
    )
    if not profile:
        return {"peak_bytes": 0, "peak_layer": None, "layers": []}
    peaks = [
        (entry["input_bytes"] + entry["output_bytes"], entry["index"], entry["layer"])
        for entry in profile
    ]
    peak_bytes, index, name = max(peaks)
    return {
        "peak_bytes": int(peak_bytes),
        "peak_layer": {"index": index, "layer": name},
        "layers": profile,
        "method": (
            "sequential liveness: max(input_bytes + output_bytes) per layer; "
            "excludes allocator metadata and operator workspaces"
        ),
    }


@dataclass
class Allocation:
    name: str
    offset: int
    size: int


@dataclass
class ArenaAllocator:
    """Deterministic tensor-arena simulator with coalescing free blocks."""

    capacity: int | None = None
    alignment: int = 4
    strategy: str = "best-fit"
    allocations: dict[str, Allocation] = field(default_factory=dict)
    free_blocks: list[tuple[int, int]] = field(default_factory=list)
    high_water: int = 0
    peak_live_bytes: int = 0
    allocation_count: int = 0
    failure_count: int = 0

    def __post_init__(self) -> None:
        if self.alignment < 1:
            raise ValueError("alignment must be >= 1")
        if self.strategy not in ("first-fit", "best-fit"):
            raise ValueError("strategy must be 'first-fit' or 'best-fit'")
        if self.capacity is not None:
            if self.capacity < 1:
                raise ValueError("capacity must be positive")
            self.free_blocks = [(0, self.capacity)]

    def live_bytes(self) -> int:
        return sum(allocation.size for allocation in self.allocations.values())

    def _choose_block(self, size: int) -> int | None:
        candidates = [
            (index, block)
            for index, block in enumerate(self.free_blocks)
            if block[1] >= size
        ]
        if not candidates:
            return None
        if self.strategy == "first-fit":
            return candidates[0][0]
        # best-fit: smallest adequate block, then lowest offset.
        return min(candidates, key=lambda item: (item[1][1], item[1][0]))[0]

    def allocate(self, name: str, size: int) -> Allocation:
        if name in self.allocations:
            raise ValueError(f"allocation {name!r} already live")
        if size < 0:
            raise ValueError("allocation size must be >= 0")
        aligned = align_up(size, self.alignment)
        block_index = self._choose_block(aligned)
        if block_index is not None:
            block_offset, block_size = self.free_blocks.pop(block_index)
            allocation = Allocation(name, block_offset, aligned)
            remainder = block_size - aligned
            if remainder > 0:
                self.free_blocks.append((block_offset + aligned, remainder))
            self.free_blocks.sort()
        else:
            offset = align_up(self.high_water, self.alignment)
            if self.capacity is not None and offset + aligned > self.capacity:
                self.failure_count += 1
                raise MemoryError(f"cannot allocate {aligned} bytes for {name!r}")
            allocation = Allocation(name, offset, aligned)
            self.high_water = offset + aligned

        self.allocations[name] = allocation
        self.high_water = max(self.high_water, allocation.offset + allocation.size)
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes())
        self.allocation_count += 1
        return allocation

    def free(self, name: str) -> None:
        if name not in self.allocations:
            raise KeyError(f"allocation {name!r} is not live")
        allocation = self.allocations.pop(name)
        self.free_blocks.append((allocation.offset, allocation.size))
        self._coalesce()

    def _coalesce(self) -> None:
        self.free_blocks.sort()
        merged: list[tuple[int, int]] = []
        for offset, size in self.free_blocks:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                previous_offset, previous_size = merged[-1]
                merged[-1] = (previous_offset, previous_size + size)
            else:
                merged.append((offset, size))
        self.free_blocks = merged

    def largest_free_block(self) -> int:
        return max((size for _, size in self.free_blocks), default=0)

    def external_fragmentation(self) -> float:
        """Largest-free-block deficit relative to total free bytes, in [0, 1).

        Zero means all free memory is one contiguous block.
        """
        total_free = sum(size for _, size in self.free_blocks)
        if total_free == 0:
            return 0.0
        return 1.0 - self.largest_free_block() / total_free


def simulate_sequential_arena(
    model: Sequential,
    input_shape: tuple[int, ...] | None = None,
    *,
    bytes_per_element: int = 4,
    alignment: int = 4,
    strategy: str = "best-fit",
    capacity: int | None = None,
) -> dict:
    """Run the sequential liveness schedule through an arena allocator."""
    shape = tuple(input_shape or model.input_shape)
    arena = ArenaAllocator(capacity=capacity, alignment=alignment, strategy=strategy)
    schedule: list[dict] = []

    current = "input"
    arena.allocate(current, tensor_bytes(shape, bytes_per_element=bytes_per_element, alignment=alignment))
    schedule.append({"action": "allocate", "name": current, "bytes": arena.allocations[current].size})

    for index, layer in enumerate(model.layers):
        output = layer.output_shape(shape)
        name = f"layer{index}.output"
        try:
            arena.allocate(
                name,
                tensor_bytes(output, bytes_per_element=bytes_per_element, alignment=alignment),
            )
        except MemoryError:
            schedule.append({"action": "oom", "name": name})
            break
        schedule.append(
            {
                "action": "allocate",
                "name": name,
                "bytes": arena.allocations[name].size,
            }
        )
        arena.free(current)
        schedule.append({"action": "free", "name": current})
        current = name
        shape = output

    return {
        "arena": arena,
        "schedule": schedule,
        "final_live_bytes": arena.live_bytes(),
        "peak_live_bytes": arena.peak_live_bytes,
        "high_water_bytes": arena.high_water,
        "allocation_count": arena.allocation_count,
        "failure_count": arena.failure_count,
        "external_fragmentation": arena.external_fragmentation(),
        "strategy": strategy,
        "alignment": alignment,
        "capacity": capacity,
    }


def model_memory_report(
    model: Sequential,
    *,
    input_shape: tuple[int, ...] | None = None,
    precision_bits: int = 32,
    alignment: int = 4,
) -> dict:
    """Combine parameter, activation and arena estimates in one document."""
    peak = estimate_peak_activation_bytes(
        model, input_shape, bytes_per_element=max(1, precision_bits // 8), alignment=alignment
    )
    arena = simulate_sequential_arena(
        model,
        input_shape,
        bytes_per_element=max(1, precision_bits // 8),
        alignment=alignment,
    )
    return {
        "parameters": model.parameter_count(),
        "macs": model.macs(input_shape)["total_macs"],
        "parameter_bytes": estimate_parameter_bytes(model, bits=precision_bits),
        "activation_peak_bytes": peak["peak_bytes"],
        "activation_peak_layer": peak["peak_layer"],
        "arena_high_water_bytes": arena["high_water_bytes"],
        "arena_peak_live_bytes": arena["peak_live_bytes"],
        "precision_bits": precision_bits,
        "alignment_bytes": alignment,
        "method": (
            "model-based estimate; not a measurement of target SRAM. "
            "Excludes allocator metadata and operator workspaces."
        ),
    }
