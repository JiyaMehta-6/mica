"""Power and energy accounting from explicitly documented assumptions.

Battery life and energy-per-inference numbers are only as good as the current,
voltage and timing constants behind them. This module keeps every input visible:
a :class:`PowerState` is a named current draw at a stated voltage, and every
derived value is a pure function of those constants.

Nothing here measures silicon. Experiments that use this module are labelled
``simulated-hardware`` unless they separately measure a host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def power_mw(voltage_v: float, current_ma: float) -> float:
    """Electrical power in milliwatts from volts and milliamps."""
    if voltage_v <= 0.0 or not np.isfinite(voltage_v):
        raise ValueError("voltage_v must be finite and positive")
    if current_ma < 0.0 or not np.isfinite(current_ma):
        raise ValueError("current_ma must be finite and non-negative")
    return float(voltage_v * current_ma)


def energy_mj(voltage_v: float, current_ma: float, duration_ms: float) -> float:
    """Energy in millijoules for a constant draw over a duration.

    ``E = V * I * t``. With ``I`` in milliamps and ``t`` in milliseconds,
    ``V * I * t`` is in microjoules, so the result is divided by 1000 to give
    millijoules:

        E_mJ = V * I_mA * t_ms / 1000
    """
    if duration_ms < 0.0 or not np.isfinite(duration_ms):
        raise ValueError("duration_ms must be finite and non-negative")
    return float(voltage_v * current_ma * duration_ms / 1000.0)


@dataclass(frozen=True)
class PowerState:
    """A named current draw at a fixed supply voltage."""

    name: str
    current_ma: float
    voltage_v: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("state name must not be empty")
        if self.current_ma < 0.0 or not np.isfinite(self.current_ma):
            raise ValueError("current_ma must be finite and non-negative")
        if self.voltage_v <= 0.0 or not np.isfinite(self.voltage_v):
            raise ValueError("voltage_v must be finite and positive")

    @property
    def power_mw(self) -> float:
        return power_mw(self.voltage_v, self.current_ma)

    def energy_mj(self, duration_ms: float) -> float:
        return energy_mj(self.voltage_v, self.current_ma, duration_ms)


def total_energy_mj(states: Iterable[tuple[PowerState, float]]) -> float:
    """Sum ``state.energy_mj(duration_ms)`` over a (state, duration) sequence."""
    total = 0.0
    for state, duration_ms in states:
        total += state.energy_mj(duration_ms)
    return float(total)


def average_current_ma(
    states: Sequence[tuple[PowerState, float]],
    *,
    cycle_duration_ms: float | None = None,
) -> float:
    """Charge-weighted average current over one cycle.

    The average current is total charge divided by total cycle time. If
    ``cycle_duration_ms`` is given it must be at least the sum of the listed
    durations; the remainder is treated as zero-current (for example, the
    supply is disconnected). Otherwise the listed durations define the cycle.
    """
    if not states:
        raise ValueError("at least one state is required")
    total_ms = 0.0
    total_charge_ma_ms = 0.0
    for state, duration_ms in states:
        if duration_ms < 0.0:
            raise ValueError("durations must be non-negative")
        total_ms += duration_ms
        total_charge_ma_ms += state.current_ma * duration_ms
    if cycle_duration_ms is not None:
        if cycle_duration_ms < total_ms:
            raise ValueError("cycle_duration_ms must be >= the sum of state durations")
        total_ms = cycle_duration_ms
    if total_ms <= 0.0:
        raise ValueError("cycle duration must be positive")
    return float(total_charge_ma_ms / total_ms)


def battery_life_hours(
    capacity_mah: float,
    average_current_ma: float,
    *,
    derating: float = 1.0,
    cutoff_fraction: float = 0.0,
) -> float:
    """Estimated battery life in hours with optional derating and cutoff.

    ``derating`` models capacity lost to temperature, age and converter
    efficiency; ``cutoff_fraction`` models unusable capacity at end of
    discharge. Both are assumptions, not measurements.
    """
    if capacity_mah <= 0.0 or not np.isfinite(capacity_mah):
        raise ValueError("capacity_mah must be finite and positive")
    if average_current_ma <= 0.0 or not np.isfinite(average_current_ma):
        raise ValueError("average_current_ma must be finite and positive")
    if not 0.0 < derating <= 1.0:
        raise ValueError("derating must lie in (0, 1]")
    if not 0.0 <= cutoff_fraction < 1.0:
        raise ValueError("cutoff_fraction must lie in [0, 1)")
    usable_mah = capacity_mah * derating * (1.0 - cutoff_fraction)
    return float(usable_mah / average_current_ma)


def duty_cycle_current(
    active_current_ma: float,
    sleep_current_ma: float,
    *,
    active_ms: float,
    period_ms: float,
) -> float:
    """Average current for a rectangular active/sleep duty cycle."""
    if period_ms <= 0.0:
        raise ValueError("period_ms must be positive")
    if not 0.0 <= active_ms <= period_ms:
        raise ValueError("active_ms must lie in [0, period_ms]")
    if active_current_ma < 0.0 or sleep_current_ma < 0.0:
        raise ValueError("currents must be non-negative")
    active_fraction = active_ms / period_ms
    return float(
        active_fraction * active_current_ma
        + (1.0 - active_fraction) * sleep_current_ma
    )


def current_from_shunt_voltage(
    shunt_voltage_v: float,
    *,
    resistance_ohm: float,
    gain: float = 1.0,
) -> float:
    """Current in amperes from a measured voltage across a shunt.

    ``shunt_voltage_v`` is after any amplifier, so the raw shunt drop is
    ``shunt_voltage_v / gain``.
    """
    if resistance_ohm <= 0.0 or not np.isfinite(resistance_ohm):
        raise ValueError("resistance_ohm must be finite and positive")
    if gain <= 0.0 or not np.isfinite(gain):
        raise ValueError("gain must be finite and positive")
    if not np.isfinite(shunt_voltage_v):
        raise ValueError("shunt_voltage_v must be finite")
    return float(shunt_voltage_v / gain / resistance_ohm)


def adc_current_resolution(
    *,
    resistance_ohm: float,
    gain: float,
    adc_bits: int,
    reference_v: float,
) -> float:
    """One ADC code in amperes after shunt amplification."""
    if adc_bits < 1:
        raise ValueError("adc_bits must be >= 1")
    if reference_v <= 0.0 or not np.isfinite(reference_v):
        raise ValueError("reference_v must be finite and positive")
    step_v = reference_v / (2**adc_bits)
    return current_from_shunt_voltage(step_v, resistance_ohm=resistance_ohm, gain=gain)


def current_measurement_uncertainty(
    *,
    resistance_ohm: float,
    gain: float,
    gain_error_fraction: float,
    offset_v: float,
    adc_bits: int,
    reference_v: float,
    noise_v_rms: float,
    samples: int = 1,
    true_current_a: float = 0.0,
) -> dict[str, float]:
    """First-order uncertainty budget for a shunt + ADC current measurement.

    Contributions:

    * ADC quantisation, modelled as a uniform error with RMS ``step / sqrt(12)``;
    * amplifier offset, zero-mean rectangular ±``offset_v``;
    * gain error, a rectangular ±``gain_error_fraction`` relative term;
    * additive noise, reduced by ``sqrt(samples)`` for the averaged result.

    The returned absolute uncertainties are one standard deviation in amperes.
    They are combined in quadrature. This is an engineering estimate, not a
    calibration certificate.
    """
    if not 0.0 <= gain_error_fraction < 1.0:
        raise ValueError("gain_error_fraction must lie in [0, 1)")
    if offset_v < 0.0 or noise_v_rms < 0.0:
        raise ValueError("offset and noise must be non-negative")
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if true_current_a < 0.0:
        raise ValueError("true_current_a must be non-negative")

    step_a = adc_current_resolution(
        resistance_ohm=resistance_ohm,
        gain=gain,
        adc_bits=adc_bits,
        reference_v=reference_v,
    )
    quantization_a = step_a / np.sqrt(12.0)
    offset_a = current_from_shunt_voltage(
        offset_v / np.sqrt(3.0), resistance_ohm=resistance_ohm, gain=gain
    )
    gain_a = true_current_a * gain_error_fraction / np.sqrt(3.0)
    noise_a = current_from_shunt_voltage(
        noise_v_rms / np.sqrt(samples), resistance_ohm=resistance_ohm, gain=gain
    )
    terms = {
        "quantization_a": float(quantization_a),
        "offset_a": float(offset_a),
        "gain_a": float(gain_a),
        "noise_a": float(noise_a),
    }
    combined = float(np.sqrt(sum(value * value for value in terms.values())))
    relative = combined / true_current_a if true_current_a > 0.0 else float("inf")
    return {
        **terms,
        "combined_a": combined,
        "relative": relative,
        "adc_step_a": float(step_a),
    }


def apply_derating(
    base_capacity_mah: float,
    *,
    temperature_factor: float = 1.0,
    age_factor: float = 1.0,
    converter_efficiency: float = 1.0,
) -> float:
    """Combine independent capacity derating factors multiplicatively."""
    for name, factor in {
        "temperature_factor": temperature_factor,
        "age_factor": age_factor,
        "converter_efficiency": converter_efficiency,
    }.items():
        if not 0.0 < factor <= 1.0:
            raise ValueError(f"{name} must lie in (0, 1]")
    return float(
        base_capacity_mah * temperature_factor * age_factor * converter_efficiency
    )
