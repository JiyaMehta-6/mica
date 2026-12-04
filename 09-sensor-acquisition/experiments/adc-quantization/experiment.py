"""ADC resolution, noise and effective number of bits.

A full-scale 300 Hz sine is sampled at 4 kHz and quantised by an ideal unipolar
ADC at 6 to 16 bits. Additive Gaussian noise is injected at 0, 0.5, 1 and 2 LSB
before quantisation. SNR is measured against the clean analytic sine and
converted to an effective number of bits.

The ADC is a transfer-function model. It does not model INL, DNL, aperture
jitter, reference drift or a real converter.
"""

from __future__ import annotations

import numpy as np

from mica.acquisition import ADCSpec, adc_quantize, enob_from_snr, sample_sinusoid, sine_snr_db
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="09-sensor-acquisition",
    slug="adc-quantization",
    title="ADC resolution, noise and effective bits",
    description=(
        "Quantise a full-scale sine at 6-16 bits with 0-2 LSB of additive "
        "noise; measure SNR, ENOB and LSB size."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    vref = float(config.get("vref", 3.3))
    bit_depths = [int(value) for value in config.get("bits", [6, 8, 10, 12])]
    noise_levels = [float(value) for value in config.get("noise_lsb", [0.0])]
    frequency = float(config.get("frequency_hz", 300))
    sample_rate = float(config.get("sample_rate_hz", 4000))
    samples = int(config.get("samples", 4000))

    rng = np.random.default_rng(context.seed)
    cycles = max(1, round(frequency * samples / sample_rate))
    coherent_frequency = cycles * sample_rate / samples
    amplitude = 0.499 * vref
    ideal = sample_sinusoid(
        coherent_frequency,
        sample_rate,
        samples,
        amplitude=amplitude,
        phase=0.0,
    ) + vref / 2.0
    ideal_ac = ideal - vref / 2.0

    rows = []
    for bits in bit_depths:
        spec = ADCSpec(vref=vref, bits=bits)
        for noise_lsb in noise_levels:
            noise_std = noise_lsb * spec.lsb
            noisy = ideal + rng.normal(0.0, noise_std, size=samples)
            codes, reconstructed, clipped = adc_quantize(noisy, spec)
            snr = sine_snr_db(ideal_ac, reconstructed - vref / 2.0)
            rows.append(
                {
                    "bits": bits,
                    "lsb_volts": spec.lsb,
                    "lsb_microvolts": spec.lsb * 1e6,
                    "noise_lsb": noise_lsb,
                    "noise_volts": noise_std,
                    "snr_db": snr,
                    "enob": enob_from_snr(snr),
                    "ideal_snr_db": 6.02 * bits + 1.76,
                    "clipped_fraction": clipped,
                    "codes_used": int(np.unique(codes).size),
                }
            )

    clean_rows = [row for row in rows if row["noise_lsb"] == 0.0]
    figure = plot_series(
        [row["bits"] for row in clean_rows],
        {
            f"{noise:.1f} LSB noise": [
                row["enob"]
                for row in rows
                if row["noise_lsb"] == noise
            ]
            for noise in noise_levels
        },
        context.figure_path("enob-vs-bits.png"),
        title="Effective bits versus ADC resolution (simulation)",
        xlabel="nominal ADC bits",
        ylabel="effective number of bits",
    )

    by_key = {
        (row["bits"], row["noise_lsb"]): row for row in rows
    }
    metrics = {
        "bit_depths": {
            "value": len(bit_depths),
            "unit": "settings",
            "direction": "neutral",
        },
        "noise_levels": {
            "value": len(noise_levels),
            "unit": "settings",
            "direction": "neutral",
        },
        "enob_12bit_clean": {
            "value": by_key[(12, 0.0)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "enob_12bit_0_5lsb": {
            "value": by_key[(12, 0.5)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "enob_12bit_1lsb": {
            "value": by_key[(12, 1.0)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "enob_12bit_2lsb": {
            "value": by_key[(12, 2.0)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "enob_16bit_clean": {
            "value": by_key[(16, 0.0)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "enob_8bit_clean": {
            "value": by_key[(8, 0.0)]["enob"],
            "unit": "bits",
            "direction": "higher",
        },
        "lsb_12bit_microvolts": {
            "value": by_key[(12, 0.0)]["lsb_microvolts"],
            "unit": "µV",
            "direction": "neutral",
        },
        "lsb_16bit_microvolts": {
            "value": by_key[(16, 0.0)]["lsb_microvolts"],
            "unit": "µV",
            "direction": "neutral",
        },
    }

    notes = [
        "The ADC is an ideal unipolar transfer function over [0, vref] with rounding and clipping; INL, DNL and reference drift are not modelled.",
        "The input is a full-scale sine at a coherent frequency (300 cycles in 4,000 samples) to avoid spectral leakage in any later FFT use.",
        "Noise is additive Gaussian, injected before quantisation, and specified in LSB units of the converter under test.",
        "SNR is computed in the time domain against the analytic sine with the DC midpoint removed, so it includes quantisation error and additive noise but not harmonic distortion from a non-ideal converter.",
        "ENOB uses (SNR - 1.76) / 6.02, the usual full-scale-sine conversion. It is an error-based estimate, not a SINAD measurement.",
        "This is a signal-chain simulation, not a measurement of a specific ADC or board.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "vref": vref,
            "bits": bit_depths,
            "noise_lsb": noise_levels,
            "coherent_frequency_hz": coherent_frequency,
            "sample_rate_hz": sample_rate,
            "samples": samples,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
