"""Fault-tolerance primitives: watchdogs, fault injection and recovery timing.

Three groups of helpers live here:

* heartbeat-gap and watchdog statistics, including the trade-off between a
  short timeout (fast detection) and false resets from scheduling jitter;
* deterministic fault injection into float32 inputs, activations and model
  parameters, plus a CRC-32 checksum for parameter integrity;
* a staged recovery-time model for cold boot, task restart and warm standby.

Everything is a model or a controlled software injection. No watchdog hardware,
brown-out detector or reset controller is exercised.
"""

from __future__ import annotations

import zlib

import numpy as np

from .nn.model import Sequential


def lognormal_gaps_s(
    median_ms: float,
    sigma: float,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Heartbeat gaps with a lognormal distribution, in seconds.

    ``median_ms`` is the median gap and ``sigma`` is the shape parameter of the
    underlying normal. This keeps gaps positive and gives a realistic
    right-skewed tail for scheduling delays.
    """
    if median_ms <= 0.0 or not np.isfinite(median_ms):
        raise ValueError("median_ms must be finite and positive")
    if sigma < 0.0 or not np.isfinite(sigma):
        raise ValueError("sigma must be finite and non-negative")
    if size < 1:
        raise ValueError("size must be >= 1")
    return rng.lognormal(
        mean=np.log(median_ms / 1000.0), sigma=sigma, size=size
    )


def watchdog_summary(gaps_s: np.ndarray, timeout_s: float) -> dict:
    """Count heartbeat gaps that exceed a watchdog timeout."""
    gaps = np.asarray(gaps_s, dtype=np.float64).ravel()
    if gaps.size < 1:
        raise ValueError("gaps must be non-empty")
    if np.any(gaps <= 0.0) or not np.all(np.isfinite(gaps)):
        raise ValueError("gaps must be finite and positive")
    if timeout_s <= 0.0 or not np.isfinite(timeout_s):
        raise ValueError("timeout_s must be finite and positive")

    misses = int(np.sum(gaps > timeout_s))
    return {
        "gaps": int(gaps.size),
        "misses": misses,
        "false_reset_rate": float(misses / gaps.size),
        "false_resets_per_1000": float(1000.0 * misses / gaps.size),
        "longest_gap_s": float(np.max(gaps)),
        "mean_gap_s": float(np.mean(gaps)),
        "p99_gap_s": float(np.quantile(gaps, 0.99)),
    }


def detection_latency_s(timeout_s: float, phase_s: float) -> float:
    """Time from a fault to watchdog reset.

    ``phase_s`` is how long before the fault the last kick occurred. A fault
    that arrives later in the interval is detected sooner.
    """
    if timeout_s <= 0.0 or not np.isfinite(timeout_s):
        raise ValueError("timeout_s must be finite and positive")
    if phase_s < 0.0 or phase_s > timeout_s or not np.isfinite(phase_s):
        raise ValueError("phase_s must lie in [0, timeout_s]")
    return float(timeout_s - phase_s)


def flip_float32_bit(
    array: np.ndarray,
    flat_index: int,
    bit_index: int,
) -> np.ndarray:
    """Return a copy with one bit of one float32 element flipped."""
    result = np.array(array, dtype=np.float32, copy=True, order="C")
    if result.size < 1:
        raise ValueError("array must not be empty")
    if not 0 <= flat_index < result.size:
        raise ValueError("flat_index is out of range")
    if not 0 <= bit_index < 32:
        raise ValueError("bit_index must lie in [0, 31]")
    view = result.reshape(-1).view(np.uint32)
    view[flat_index] ^= np.uint32(1 << bit_index)
    return result


def flip_random_bit_per_sample(
    array: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Flip one random float32 bit in every sample of a batched array.

    ``array`` must have a leading sample axis and at least two dimensions. The
    returned list records ``(sample, flat_index, bit_index)`` per sample.
    """
    result = np.array(array, dtype=np.float32, copy=True, order="C")
    if result.ndim < 2:
        raise ValueError("array must have a leading sample axis")
    samples = result.shape[0]
    if samples < 1:
        raise ValueError("array must not be empty")
    view = result.reshape(samples, -1).view(np.uint32)
    elements = view.shape[1]
    flips: list[tuple[int, int, int]] = []
    for sample in range(samples):
        flat_index = int(rng.integers(0, elements))
        bit_index = int(rng.integers(0, 32))
        view[sample, flat_index] ^= np.uint32(1 << bit_index)
        flips.append((sample, flat_index, bit_index))
    return result, flips


def set_random_pixel_per_sample(
    array: np.ndarray,
    rng: np.random.Generator,
    value: float,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Set one random element per sample to ``value`` (0, 1 or NaN)."""
    result = np.array(array, dtype=np.float32, copy=True, order="C")
    if result.ndim < 2:
        raise ValueError("array must have a leading sample axis")
    samples = result.shape[0]
    if samples < 1:
        raise ValueError("array must not be empty")
    flat = result.reshape(samples, -1)
    assignments: list[tuple[int, int]] = []
    for sample in range(samples):
        index = int(rng.integers(0, flat.shape[1]))
        flat[sample, index] = np.float32(value)
        assignments.append((sample, index))
    return result, assignments


def checksum_arrays(arrays: list[np.ndarray]) -> int:
    """CRC-32 over a sequence of arrays, in order."""
    checksum = 0
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        checksum = zlib.crc32(contiguous.tobytes(), checksum)
    return int(checksum & 0xFFFFFFFF)


def model_checksum(model: Sequential) -> int:
    """CRC-32 over all parameters, layer by layer with sorted keys."""
    arrays = [
        model.layers[index].params[key]
        for index in range(len(model.layers))
        for key in sorted(model.layers[index].params)
    ]
    return checksum_arrays(arrays)


def flip_random_parameter(
    model: Sequential,
    rng: np.random.Generator,
) -> tuple[Sequential, dict]:
    """Copy a model and flip one bit in one randomly chosen parameter array."""
    references = [
        (index, key)
        for index, layer in enumerate(model.layers)
        for key in sorted(layer.params)
        if np.asarray(layer.params[key]).dtype == np.float32
    ]
    if not references:
        raise ValueError("model has no float32 parameters")

    copy_model = model.copy()
    layer_index, key = references[int(rng.integers(0, len(references)))]
    source = np.asarray(copy_model.layers[layer_index].params[key], dtype=np.float32)
    flat_index = int(rng.integers(0, source.size))
    bit_index = int(rng.integers(0, 32))
    mutated = flip_float32_bit(source, flat_index, bit_index)
    copy_model.layers[layer_index].params[key] = mutated
    return copy_model, {
        "layer_index": layer_index,
        "layer": copy_model.layers[layer_index].name,
        "parameter": key,
        "flat_index": flat_index,
        "bit_index": bit_index,
    }


def forward_with_activation_fault(
    model: Sequential,
    inputs: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Run a forward pass and flip one activation bit per sample at one layer."""
    current = np.asarray(inputs, dtype=np.float32)
    chosen = int(rng.integers(0, len(model.layers)))
    info = None
    for index, layer in enumerate(model.layers):
        current = layer.forward(current)
        if index == chosen:
            current, flips = flip_random_bit_per_sample(current, rng)
            info = {
                "layer_index": index,
                "layer": layer.name,
                "flips": len(flips),
            }
    if info is None:
        raise RuntimeError("no layer selected for activation fault")
    return current, info


def summarize_recovery_times(
    times_s: np.ndarray,
    *,
    inference_period_s: float,
) -> dict:
    """Summarise recovery-time samples and the inference slots they miss."""
    times = np.asarray(times_s, dtype=np.float64).ravel()
    if times.size < 1:
        raise ValueError("times must be non-empty")
    if np.any(times < 0.0) or not np.all(np.isfinite(times)):
        raise ValueError("times must be finite and non-negative")
    if inference_period_s <= 0.0 or not np.isfinite(inference_period_s):
        raise ValueError("inference_period_s must be finite and positive")

    lost_slots = np.floor(times / inference_period_s).astype(np.int64)
    return {
        "samples": int(times.size),
        "mean_s": float(np.mean(times)),
        "p50_s": float(np.quantile(times, 0.50)),
        "p95_s": float(np.quantile(times, 0.95)),
        "p99_s": float(np.quantile(times, 0.99)),
        "max_s": float(np.max(times)),
        "lost_slots_mean": float(np.mean(lost_slots)),
        "lost_slots_p99": int(np.quantile(lost_slots, 0.99)),
    }


def recovery_sample(
    strategy: str,
    *,
    model_size_mb: float,
    boot_rom_ms: float,
    bootloader_ms: float,
    firmware_init_ms: float,
    flash_read_mbps: float,
    checksum_mbps: float,
    warmup_ms: float,
    task_restart_ms: float,
    buffer_init_ms: float,
    cached_warmup_ms: float,
    standby_switch_ms: float,
    verify_model: bool = True,
    rng: np.random.Generator | None = None,
    jitter_sigma: float = 0.0,
) -> float:
    """One recovery-time sample in seconds for a named strategy.

    Strategies:

    * ``cold`` — boot ROM, bootloader, firmware init, load the model from
      flash, optionally verify its checksum, then warm up;
    * ``cached`` — restart the inference task while the model stays in RAM,
      reinitialise buffers and warm up;
    * ``standby`` — switch to an already initialised instance.

    A lognormal jitter multiplier is applied independently to each stage when
    ``jitter_sigma`` is positive.
    """
    if model_size_mb < 0.0 or not np.isfinite(model_size_mb):
        raise ValueError("model_size_mb must be finite and non-negative")
    for value in (
        boot_rom_ms,
        bootloader_ms,
        firmware_init_ms,
        flash_read_mbps,
        checksum_mbps,
        warmup_ms,
        task_restart_ms,
        buffer_init_ms,
        cached_warmup_ms,
        standby_switch_ms,
    ):
        if value < 0.0 or not np.isfinite(value):
            raise ValueError("stage times must be finite and non-negative")
    if flash_read_mbps <= 0.0 or checksum_mbps <= 0.0:
        raise ValueError("bandwidths must be positive")
    if jitter_sigma < 0.0 or not np.isfinite(jitter_sigma):
        raise ValueError("jitter_sigma must be finite and non-negative")

    def jitter() -> float:
        if rng is None or jitter_sigma == 0.0:
            return 1.0
        return float(rng.lognormal(mean=0.0, sigma=jitter_sigma))

    load_ms = model_size_mb / flash_read_mbps * 1000.0
    verify_ms = model_size_mb / checksum_mbps * 1000.0 if verify_model else 0.0

    if strategy == "cold":
        stages = [
            boot_rom_ms,
            bootloader_ms,
            firmware_init_ms,
            load_ms,
            verify_ms,
            warmup_ms,
        ]
    elif strategy == "cached":
        stages = [task_restart_ms, buffer_init_ms, cached_warmup_ms]
    elif strategy == "standby":
        stages = [standby_switch_ms, cached_warmup_ms]
    else:
        raise ValueError("strategy must be cold, cached or standby")

    return float(sum(stage * jitter() for stage in stages) / 1000.0)
