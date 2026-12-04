"""Streaming primitives: circular buffers, windows and event-stream models.

Everything here is deliberately small and explicit so the behaviour can be
tested: a fixed-capacity ring buffer, window slicers, a synthetic event stream
with known ground truth, and simple sample-loss corruptions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CircularBuffer:
    """Fixed-capacity ring buffer with overwrite-oldest semantics.

    The backing array is allocated once. ``push`` never allocates; when the
    buffer is full the oldest sample is overwritten and ``dropped`` increments.
    """

    def __init__(self, capacity: int, dtype=np.float32) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._data = np.zeros(capacity, dtype=dtype)
        self._capacity = int(capacity)
        self._start = 0
        self._count = 0
        self._dropped = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def count(self) -> int:
        return self._count

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def is_full(self) -> bool:
        return self._count == self._capacity

    def clear(self) -> None:
        self._start = 0
        self._count = 0
        self._dropped = 0

    def push(self, value: float) -> bool:
        """Push one value; return True if an older value was overwritten."""
        index = (self._start + self._count) % self._capacity
        self._data[index] = value
        if self._count == self._capacity:
            self._start = (self._start + 1) % self._capacity
            self._dropped += 1
            return True
        self._count += 1
        return False

    def push_many(self, values: np.ndarray) -> int:
        """Push every value; return the number of overwritten samples."""
        array = np.asarray(values).ravel()
        overwritten = 0
        for value in array:
            if self.push(float(value)):
                overwritten += 1
        return overwritten

    def latest(self, count: int | None = None) -> np.ndarray:
        """Return the newest ``count`` samples in chronological order.

        If fewer samples are available, all available samples are returned.
        A negative count is rejected; zero returns an empty array.
        """
        if count is None:
            count = self._count
        if count < 0:
            raise ValueError("count must be non-negative")
        count = min(int(count), self._count)
        if count == 0:
            return np.empty(0, dtype=self._data.dtype)
        start = (self._start + self._count - count) % self._capacity
        if start + count <= self._capacity:
            return self._data[start : start + count].copy()
        first = self._capacity - start
        return np.concatenate(
            (self._data[start:], self._data[: count - first])
        )

    def to_array(self) -> np.ndarray:
        """Return the full buffer in chronological order."""
        return self.latest(self._count)


def sliding_windows(
    signal: np.ndarray, window_length: int, hop_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract overlapping windows.

    Returns ``(windows, starts)`` where ``windows`` has shape
    ``(n_windows, window_length)``. Only complete windows are returned.
    """
    array = np.asarray(signal, dtype=np.float64).ravel()
    if window_length < 1:
        raise ValueError("window_length must be positive")
    if hop_length < 1:
        raise ValueError("hop_length must be positive")
    if array.size < window_length:
        return np.empty((0, window_length)), np.empty(0, dtype=np.int64)
    starts = np.arange(
        0, array.size - window_length + 1, hop_length, dtype=np.int64
    )
    index = starts[:, None] + np.arange(window_length)[None, :]
    return array[index], starts


def tumbling_windows(
    signal: np.ndarray, window_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract non-overlapping windows; the final partial window is dropped."""
    return sliding_windows(signal, window_length, window_length)


def window_rms(windows: np.ndarray) -> np.ndarray:
    """Root-mean-square of each row, ignoring NaN as missing samples."""
    array = np.asarray(windows, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("windows must be two-dimensional")
    valid = np.sum(~np.isnan(array), axis=1)
    with np.errstate(invalid="ignore"):
        energy = np.nansum(array * array, axis=1) / np.maximum(valid, 1)
    rms = np.sqrt(energy)
    rms[valid == 0] = np.nan
    return rms


def hold_missing(signal: np.ndarray) -> np.ndarray:
    """Replace NaN markers with the previous valid sample.

    A leading NaN has no previous value and is replaced with zero.
    """
    array = np.asarray(signal, dtype=np.float64).copy()
    last = 0.0
    for index in range(array.size):
        if np.isnan(array[index]):
            array[index] = last
        else:
            last = float(array[index])
    return array


@dataclass(frozen=True)
class EventStream:
    signal: np.ndarray
    truth: np.ndarray
    event_starts: np.ndarray
    event_length: int
    sample_rate: float


def synthetic_event_stream(
    n_samples: int,
    event_starts: list[int] | np.ndarray,
    *,
    sample_rate: float = 1000.0,
    event_length: int = 80,
    event_amplitude: float = 0.6,
    baseline: float = 0.0,
    noise_std: float = 0.03,
    seed: int = 0,
) -> EventStream:
    """Build a baseline-noise stream with raised tone bursts at known starts.

    Each event is a Hann-windowed 50 Hz burst of ``event_length`` samples. The
    truth mask marks exactly the samples covered by an event, which lets a
    window detector be scored in samples rather than frames.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if event_length < 1:
        raise ValueError("event_length must be positive")
    starts = np.asarray(sorted(int(value) for value in event_starts), dtype=np.int64)
    if np.any(starts < 0) or np.any(starts >= n_samples):
        raise ValueError("event starts must lie inside the stream")

    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, noise_std, size=n_samples) + baseline
    truth = np.zeros(n_samples, dtype=bool)
    time = np.arange(event_length, dtype=np.float64) / sample_rate
    shape = np.hanning(event_length)
    for start in starts:
        stop = min(start + event_length, n_samples)
        length = stop - start
        burst = event_amplitude * shape[:length] * np.sin(
            2.0 * np.pi * 50.0 * time[:length]
        )
        signal[start:stop] += burst
        truth[start:stop] = True

    return EventStream(
        signal=signal,
        truth=truth,
        event_starts=starts,
        event_length=event_length,
        sample_rate=sample_rate,
    )


def corrupt_stream(
    signal: np.ndarray,
    mode: str,
    rate: float,
    *,
    seed: int = 0,
    delay_samples: int = 0,
) -> np.ndarray:
    """Apply a deterministic sample-loss corruption.

    Modes:
    - ``drop``: mark a fraction of samples as missing with NaN.
    - ``duplicate``: replace a fraction of samples with the previous value.
    - ``delay``: shift the stream by ``delay_samples`` and zero-fill the start.

    ``rate`` must be in [0, 1) for drop and duplicate. ``delay`` ignores it.
    """
    array = np.asarray(signal, dtype=np.float64).copy()
    if mode == "delay":
        if delay_samples < 0:
            raise ValueError("delay_samples must be non-negative")
        if delay_samples == 0:
            return array
        shifted = np.zeros_like(array)
        shifted[delay_samples:] = array[:-delay_samples]
        return shifted
    if mode not in {"drop", "duplicate"}:
        raise ValueError(f"unknown corruption mode: {mode}")
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    mask = rng.random(array.size) < rate
    if mode == "drop":
        array[mask] = np.nan
    else:
        index = np.nonzero(mask)[0]
        if index.size:
            previous = np.maximum(index - 1, 0)
            array[index] = array[previous]
    return array


def detection_latency_samples(
    windows: np.ndarray,
    starts: np.ndarray,
    threshold: float,
    event_start: int,
    event_length: int = 1,
) -> int | None:
    """Samples between an event start and the first detecting window.

    A window qualifies when its RMS exceeds ``threshold`` and it overlaps
    ``[event_start, event_start + event_length)``. The latency is the window end
    minus the event start, so it includes the window fill time. Returns None
    when no qualifying window is detected. The latency is algorithmic: it counts
    stream samples, not wall-clock time.
    """
    rms = window_rms(windows)
    length = windows.shape[1]
    event_stop = event_start + max(1, int(event_length))
    for value, start in zip(rms, starts):
        stop = int(start) + length
        overlaps = int(start) < event_stop and stop > event_start
        if overlaps and value > threshold:
            return int(max(0, stop - event_start))
    return None
