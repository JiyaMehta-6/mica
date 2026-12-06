"""Lumped thermal and frequency-scaling models.

Two independent models live here because they answer different questions:

* :class:`ThermalModel` is a single-node RC network. It predicts how a board's
  temperature approaches a steady state under a power profile and how long it
  takes to cross a throttle threshold.
* :func:`scale_latency` separates the part of a workload that scales with clock
  frequency from the part that does not. Memory access, bus transactions and
  fixed overheads bound the speed-up from raising the clock.

Both are models with documented parameters. They are not measurements of a
particular board's thermal resistance, heat capacity or clock tree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThermalModel:
    """Single-node thermal model.

    The node has heat capacity ``C`` (J/K) and thermal resistance ``R`` (K/W) to
    an ambient at ``T_amb``. With input power ``P`` the exact update over a step
    ``dt`` is

        T_inf = T_amb + P * R
        T_new = T_inf + (T_old - T_inf) * exp(-dt / (R * C))

    which is stable for any step size, unlike a forward-Euler update.
    """

    ambient_c: float
    resistance_c_per_w: float
    capacitance_j_per_c: float
    temperature_c: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.ambient_c):
            raise ValueError("ambient_c must be finite")
        if self.resistance_c_per_w <= 0.0:
            raise ValueError("resistance_c_per_w must be positive")
        if self.capacitance_j_per_c <= 0.0:
            raise ValueError("capacitance_j_per_c must be positive")
        if self.temperature_c is None:
            self.temperature_c = float(self.ambient_c)
        if not np.isfinite(self.temperature_c):
            raise ValueError("temperature_c must be finite")

    @property
    def time_constant_s(self) -> float:
        """Thermal time constant ``R * C`` in seconds."""
        return float(self.resistance_c_per_w * self.capacitance_j_per_c)

    def steady_state_c(self, power_w: float) -> float:
        if power_w < 0.0 or not np.isfinite(power_w):
            raise ValueError("power_w must be finite and non-negative")
        return float(self.ambient_c + power_w * self.resistance_c_per_w)

    def step(self, power_w: float, dt_s: float) -> float:
        if dt_s <= 0.0 or not np.isfinite(dt_s):
            raise ValueError("dt_s must be finite and positive")
        target = self.steady_state_c(power_w)
        decay = float(np.exp(-dt_s / self.time_constant_s))
        self.temperature_c = target + (self.temperature_c - target) * decay
        return float(self.temperature_c)

    def time_to_reach_s(
        self,
        power_w: float,
        threshold_c: float,
        *,
        max_time_s: float = 1e6,
        tolerance_c: float = 1e-6,
    ) -> float | None:
        """Analytic time to cross ``threshold_c`` under constant power.

        Returns ``None`` when the steady state never reaches the threshold.
        """
        target = self.steady_state_c(power_w)
        start = float(self.temperature_c)
        if threshold_c <= start:
            return 0.0
        if target <= threshold_c + tolerance_c:
            return None
        tau = self.time_constant_s
        fraction = (target - start) / (target - threshold_c)
        time_s = tau * float(np.log(fraction))
        if time_s > max_time_s:
            return None
        return float(time_s)


def scale_latency(
    base_latency_s: float,
    *,
    reference_frequency_hz: float,
    frequency_hz: float,
    memory_fraction: float,
) -> float:
    """Latency at a new clock, given the non-scaling fraction of the workload.

    ``memory_fraction`` is the share of ``base_latency_s`` that does not improve
    with frequency (memory waits, fixed bus overhead, DMA setup). The remaining
    share scales inversely with frequency.
    """
    if base_latency_s <= 0.0 or not np.isfinite(base_latency_s):
        raise ValueError("base_latency_s must be finite and positive")
    if reference_frequency_hz <= 0.0 or frequency_hz <= 0.0:
        raise ValueError("frequencies must be positive")
    if not 0.0 <= memory_fraction <= 1.0:
        raise ValueError("memory_fraction must lie in [0, 1]")
    fixed = base_latency_s * memory_fraction
    scalable = base_latency_s * (1.0 - memory_fraction)
    return float(fixed + scalable * reference_frequency_hz / frequency_hz)


def speedup(
    *,
    reference_frequency_hz: float,
    frequency_hz: float,
    memory_fraction: float,
) -> float:
    """Throughput speed-up at a higher clock relative to a reference clock."""
    base = scale_latency(
        1.0,
        reference_frequency_hz=reference_frequency_hz,
        frequency_hz=reference_frequency_hz,
        memory_fraction=memory_fraction,
    )
    new = scale_latency(
        1.0,
        reference_frequency_hz=reference_frequency_hz,
        frequency_hz=frequency_hz,
        memory_fraction=memory_fraction,
    )
    return float(base / new)


def dynamic_power_w(
    *,
    static_power_w: float,
    dynamic_power_w: float,
    reference_frequency_hz: float,
    frequency_hz: float,
    voltage_ratio: float = 1.0,
) -> float:
    """CMOS-style power: static plus dynamic scaled by frequency and V².

    ``dynamic_power_w`` is the dynamic power at the reference frequency and
    ``voltage_ratio == 1``. Dynamic power scales with `f · V²`, so lowering the
    voltage quadratically reduces it. Static/leakage power is held constant.
    """
    if static_power_w < 0.0 or dynamic_power_w < 0.0:
        raise ValueError("powers must be non-negative")
    if reference_frequency_hz <= 0.0 or frequency_hz <= 0.0:
        raise ValueError("frequencies must be positive")
    if not 0.0 < voltage_ratio <= 1.0:
        raise ValueError("voltage_ratio must lie in (0, 1]")
    dynamic = dynamic_power_w * (frequency_hz / reference_frequency_hz) * (
        voltage_ratio**2
    )
    return float(static_power_w + dynamic)


def simulate_sustained(
    *,
    model: ThermalModel,
    duration_s: float,
    dt_s: float,
    reference_frequency_hz: float,
    base_latency_s: float,
    memory_fraction: float,
    static_power_w: float,
    dynamic_power_reference_w: float,
    throttle_temperature_c: float,
    recover_temperature_c: float,
    throttled_frequency_hz: float,
    throttled_voltage_ratio: float = 1.0,
) -> dict:
    """Simulate a sustained inference loop with thermal throttling.

    The controller has hysteresis: it throttles at or above
    ``throttle_temperature_c`` and returns to full frequency at or below
    ``recover_temperature_c``. Full speed runs at the reference frequency and
    nominal voltage; the throttled state uses ``throttled_frequency_hz`` and
    ``throttled_voltage_ratio``. The returned trace is sampled every ``dt_s``.
    """
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    if not recover_temperature_c < throttle_temperature_c:
        raise ValueError("recover temperature must be below throttle temperature")
    if not 0.0 < throttled_frequency_hz < reference_frequency_hz:
        raise ValueError("throttled frequency must be below the reference")

    steps = int(round(duration_s / dt_s))
    if steps < 1:
        raise ValueError("duration is shorter than one step")

    throttled = False
    first_throttle_s: float | None = None
    throttled_steps = 0
    temperatures = []
    frequencies = []
    latencies = []

    for index in range(steps):
        temperature = float(model.temperature_c)
        if not throttled and temperature >= throttle_temperature_c:
            throttled = True
            if first_throttle_s is None:
                first_throttle_s = index * dt_s
        elif throttled and temperature <= recover_temperature_c:
            throttled = False

        frequency = (
            throttled_frequency_hz if throttled else reference_frequency_hz
        )
        if throttled:
            throttled_steps += 1
        power = dynamic_power_w(
            static_power_w=static_power_w,
            dynamic_power_w=dynamic_power_reference_w,
            reference_frequency_hz=reference_frequency_hz,
            frequency_hz=frequency,
            voltage_ratio=throttled_voltage_ratio if throttled else 1.0,
        )
        latency = scale_latency(
            base_latency_s,
            reference_frequency_hz=reference_frequency_hz,
            frequency_hz=frequency,
            memory_fraction=memory_fraction,
        )
        model.step(power, dt_s)

        temperatures.append(float(model.temperature_c))
        frequencies.append(float(frequency))
        latencies.append(float(latency))

    latencies_array = np.asarray(latencies, dtype=np.float64)
    frequencies_array = np.asarray(frequencies, dtype=np.float64)
    temperatures_array = np.asarray(temperatures, dtype=np.float64)

    initial_latency = scale_latency(
        base_latency_s,
        reference_frequency_hz=reference_frequency_hz,
        frequency_hz=reference_frequency_hz,
        memory_fraction=memory_fraction,
    )
    throttled_latency = scale_latency(
        base_latency_s,
        reference_frequency_hz=reference_frequency_hz,
        frequency_hz=throttled_frequency_hz,
        memory_fraction=memory_fraction,
    )
    return {
        "temperatures_c": temperatures_array,
        "frequencies_hz": frequencies_array,
        "latencies_s": latencies_array,
        "first_throttle_s": first_throttle_s,
        "throttled_fraction": float(throttled_steps / steps),
        "max_temperature_c": float(np.max(temperatures_array)),
        "final_temperature_c": float(temperatures_array[-1]),
        "initial_latency_s": float(initial_latency),
        "throttled_latency_s": float(throttled_latency),
        "mean_latency_s": float(np.mean(latencies_array)),
        "latency_penalty": float(throttled_latency / initial_latency - 1.0),
        "mean_frequency_hz": float(np.mean(frequencies_array)),
        "time_constant_s": model.time_constant_s,
    }
