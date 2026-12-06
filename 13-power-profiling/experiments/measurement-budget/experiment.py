"""Uncertainty budget for a shunt-plus-ADC current measurement.

A power number is only as trustworthy as the instrument that produced it. This
experiment models the four dominant error terms of a low-side shunt:

* ADC quantisation, ``step / sqrt(12)``;
* amplifier offset, ``offset / sqrt(3)``;
* gain error, ``gain_error / sqrt(3)`` relative;
* additive noise, reduced by ``sqrt(samples)``.

The terms are combined in quadrature and compared with the burden voltage
``I * R`` that the shunt imposes on the supply. The sweep covers ADC resolution,
averaging depth and shunt resistance.

The result is an engineering estimate for choosing an instrument. It is not a
calibration certificate and no physical measurement is performed.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.power import current_measurement_uncertainty

SPEC = ExperimentSpec(
    domain="13-power-profiling",
    slug="measurement-budget",
    title="Shunt and ADC uncertainty budget",
    description=(
        "Model quantisation, offset, gain and noise errors for a shunt current "
        "measurement; sweep ADC bits, averaging and shunt resistance."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    true_current_ma = float(config.get("true_current_ma", 10.0))
    true_current_a = true_current_ma / 1000.0
    resistance = float(config.get("resistance_ohm", 0.1))
    gain = float(config.get("gain", 100.0))
    gain_error = float(config.get("gain_error_fraction", 0.01))
    offset_v = float(config.get("offset_v", 0.0005))
    reference_v = float(config.get("reference_v", 3.3))
    noise_v = float(config.get("noise_v_rms", 0.0002))
    adc_bits_sweep = [int(v) for v in config.get("adc_bits_sweep", [12])]
    samples_sweep = [int(v) for v in config.get("samples_sweep", [1])]
    resistance_sweep = [
        float(v) for v in config.get("resistance_sweep_ohm", [resistance])
    ]

    def budget(bits: int, samples: int, shunt: float) -> dict[str, float]:
        result = current_measurement_uncertainty(
            resistance_ohm=shunt,
            gain=gain,
            gain_error_fraction=gain_error,
            offset_v=offset_v,
            adc_bits=bits,
            reference_v=reference_v,
            noise_v_rms=noise_v,
            samples=samples,
            true_current_a=true_current_a,
        )
        burden_v = true_current_a * shunt
        return {
            "uncertainty_a": result["combined_a"],
            "relative": result["relative"],
            "quantization_a": result["quantization_a"],
            "offset_a": result["offset_a"],
            "gain_a": result["gain_a"],
            "noise_a": result["noise_a"],
            "adc_step_a": result["adc_step_a"],
            "burden_v": burden_v,
        }

    rows = []
    for bits in adc_bits_sweep:
        for samples in samples_sweep:
            result = budget(bits, samples, resistance)
            rows.append(
                {
                    "kind": "adc_sweep",
                    "adc_bits": bits,
                    "samples": samples,
                    "resistance_ohm": resistance,
                    **result,
                }
            )

    resistance_rows = []
    for shunt in resistance_sweep:
        result = budget(12, 16, shunt)
        resistance_rows.append(
            {
                "kind": "resistance_sweep",
                "adc_bits": 12,
                "samples": 16,
                "resistance_ohm": shunt,
                **result,
            }
        )

    by_key = {
        (row["adc_bits"], row["samples"]): row
        for row in rows
    }
    base_12bit_1 = by_key[(12, 1)]
    base_12bit_64 = by_key[(12, 64)]
    best = min(rows, key=lambda row: row["relative"])
    worst_burden = max(resistance_rows, key=lambda row: row["burden_v"])

    figure_bits = plot_series(
        adc_bits_sweep,
        {
            "1 sample": [
                by_key[(bits, 1)]["relative"] * 100.0 for bits in adc_bits_sweep
            ],
            "64 samples": [
                by_key[(bits, 64)]["relative"] * 100.0 for bits in adc_bits_sweep
            ],
        },
        context.figure_path("uncertainty-vs-adc-bits.png"),
        title="Current uncertainty versus ADC resolution",
        xlabel="ADC bits",
        ylabel="relative uncertainty (percent of 10 mA)",
    )
    figure_resistance = plot_series(
        resistance_sweep,
        {
            "relative uncertainty (percent)": [
                row["relative"] * 100.0 for row in resistance_rows
            ],
            "burden voltage (mV)": [
                row["burden_v"] * 1000.0 for row in resistance_rows
            ],
        },
        context.figure_path("uncertainty-vs-shunt.png"),
        title="Uncertainty and burden versus shunt resistance",
        xlabel="shunt resistance (ohm)",
        ylabel="percent or mV",
    )

    metrics = {
        "true_current_ma": {
            "value": true_current_ma,
            "unit": "mA",
            "direction": "neutral",
        },
        "resistance_ohm": {
            "value": resistance,
            "unit": "ohm",
            "direction": "neutral",
        },
        "gain": {"value": gain, "unit": "V/V", "direction": "neutral"},
        "adc_settings": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "resistance_settings": {
            "value": len(resistance_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "quantization_12bit_a": {
            "value": base_12bit_1["quantization_a"],
            "unit": "A",
            "direction": "lower",
        },
        "relative_uncertainty_12bit_1sample": {
            "value": base_12bit_1["relative"],
            "unit": "fraction",
            "direction": "lower",
        },
        "relative_uncertainty_12bit_64samples": {
            "value": base_12bit_64["relative"],
            "unit": "fraction",
            "direction": "lower",
        },
        "averaging_gain_1_to_64": {
            "value": float(
                base_12bit_1["uncertainty_a"] / base_12bit_64["uncertainty_a"]
            ),
            "unit": "factor",
            "direction": "higher",
        },
        "best_relative_uncertainty": {
            "value": best["relative"],
            "unit": "fraction",
            "direction": "lower",
        },
        "best_adc_bits": {
            "value": best["adc_bits"],
            "unit": "bits",
            "direction": "higher",
        },
        "best_samples": {
            "value": best["samples"],
            "unit": "samples",
            "direction": "higher",
        },
        "burden_1ohm_mv": {
            "value": worst_burden["burden_v"] * 1000.0,
            "unit": "mV",
            "direction": "lower",
        },
        "burden_0p01ohm_mv": {
            "value": min(
                row["burden_v"] for row in resistance_rows
            )
            * 1000.0,
            "unit": "mV",
            "direction": "lower",
        },
        "gain_error_contribution_a": {
            "value": base_12bit_1["gain_a"],
            "unit": "A",
            "direction": "lower",
        },
        "offset_contribution_a": {
            "value": base_12bit_1["offset_a"],
            "unit": "A",
            "direction": "lower",
        },
        "noise_contribution_a": {
            "value": base_12bit_1["noise_a"],
            "unit": "A",
            "direction": "lower",
        },
    }

    notes = [
        "The true current is a fixed 10 mA; the shunt drop is 1 mV at 0.1 ohm.",
        "Amplifier gain is fixed at 100 V/V; the offset and noise are output-referred constants of 0.5 mV and 0.2 mV RMS.",
        "Quantisation is treated as independent uniform error per sample, so averaging reduces it; without dither the quantisation error can be correlated.",
        "Gain error is a fixed 1% rectangular uncertainty; it is not reduced by averaging and is proportional to the true current.",
        "Offset is a fixed rectangular uncertainty of +/-0.5 mV; it is also not reduced by averaging because a DC offset is systematic.",
        "The combined uncertainty is the quadrature sum of the four terms and is a one-sigma estimate.",
        "Burden voltage is I * R; a larger shunt improves signal-to-noise but steals supply headroom.",
        "The model ignores temperature coefficients, common-mode rejection, ADC nonlinearity, shunt tolerance and PCB layout.",
        "No instrument was used. This is an uncertainty budget for selecting measurement hardware.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows + resistance_rows,
        artifacts=[figure_bits, figure_resistance],
        notes=notes,
        config={
            "gain_error_fraction": gain_error,
            "offset_v": offset_v,
            "noise_v_rms": noise_v,
            "reference_v": reference_v,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
