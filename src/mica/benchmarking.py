"""Timing primitives used by latency, throughput and profiling experiments.

The helpers here deliberately avoid fancy timing frameworks. They use
``time.perf_counter_ns`` and return raw per-iteration samples so that
experiments can compute percentiles and inspect the distribution rather than
publishing a single mean.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


def measure_latency_ns(
    fn: Callable[[], object],
    *,
    iterations: int = 200,
    warmup: int = 20,
    inner_loops: int = 1,
) -> np.ndarray:
    """Measure wall-clock latency of ``fn`` in nanoseconds per call.

    Parameters
    ----------
    fn:
        Zero-argument callable. Any result is discarded.
    iterations:
        Number of timed samples.
    warmup:
        Number of untimed calls used to reach a steady state.
    inner_loops:
        Calls per timed sample. The elapsed time is divided by this value,
        which reduces timer overhead for very short operations.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if inner_loops < 1:
        raise ValueError("inner_loops must be >= 1")

    for _ in range(warmup):
        fn()

    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        start = time.perf_counter_ns()
        for _ in range(inner_loops):
            fn()
        elapsed = time.perf_counter_ns() - start
        samples[index] = elapsed / inner_loops
    return samples


def measure_cold_start_ns(fn: Callable[[], object]) -> int:
    """Measure a single call including first-use effects."""
    start = time.perf_counter_ns()
    fn()
    return time.perf_counter_ns() - start


def summarize_latency_ms(samples_ns: np.ndarray | list[float]) -> dict[str, float]:
    """Summarise latency samples (nanoseconds) in milliseconds."""
    values = np.asarray(samples_ns, dtype=np.float64)
    if values.size == 0:
        raise ValueError("at least one sample is required")
    if np.any(values < 0):
        raise ValueError("latency samples must be non-negative")

    milliseconds = values / 1_000_000.0
    mean = float(np.mean(milliseconds))
    std = float(np.std(milliseconds, ddof=1)) if milliseconds.size > 1 else 0.0
    p50, p90, p99 = (float(v) for v in np.percentile(milliseconds, [50, 90, 99]))
    return {
        "count": int(milliseconds.size),
        "mean_ms": mean,
        "std_ms": std,
        "cv": (std / mean) if mean > 0 else 0.0,
        "min_ms": float(np.min(milliseconds)),
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "max_ms": float(np.max(milliseconds)),
        "throughput_per_s": (1000.0 / mean) if mean > 0 else float("inf"),
    }


@dataclass
class LatencyRun:
    """Raw latencies and derived statistics for one measured operation."""

    name: str
    samples_ns: np.ndarray
    cold_start_ns: int | None = None

    def summary(self) -> dict[str, float]:
        summary = summarize_latency_ms(self.samples_ns)
        if self.cold_start_ns is not None:
            summary["cold_start_ms"] = self.cold_start_ns / 1_000_000.0
        return summary

    def to_measurements(self) -> list[dict[str, float | str]]:
        """Return per-iteration rows for percentile plots and auditability."""
        return [
            {"operation": self.name, "iteration": index, "latency_ms": float(value) / 1e6}
            for index, value in enumerate(self.samples_ns)
        ]


def median_absolute_deviation(values: list[float] | np.ndarray) -> float:
    """Median absolute deviation, a robust spread statistic."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("values must not be empty")
    median = np.median(array)
    return float(np.median(np.abs(array - median)))


def coefficient_of_variation(values: list[float] | np.ndarray) -> float:
    """Standard deviation divided by the arithmetic mean."""
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    if mean == 0:
        raise ValueError("coefficient of variation is undefined for zero mean")
    return float(statistics.stdev(array) / mean) if array.size > 1 else 0.0
