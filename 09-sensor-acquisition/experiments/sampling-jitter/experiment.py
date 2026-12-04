"""Inject sample-time jitter into a tone and measure spectral/feature damage.

A 300 Hz sine is sampled at 4 kHz with independent zero-mean Gaussian timing
error. Jitter is expressed as a fraction of the nominal sample period, from 0 to
0.5 sample. For each setting, 20 seeded trials measure the time-domain SNR
against the ideal sine and the RMSE of the MFCC features against the jitter-free
features.

This models sampling-clock jitter, not aperture jitter or phase noise, and it
does not measure a real clock or ADC.
"""

from __future__ import annotations

import math

import numpy as np

from mica.acquisition import enob_from_snr, sample_sinusoid, sine_snr_db
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.preprocessing import MFCCConfig, mfcc

SPEC = ExperimentSpec(
    domain="09-sensor-acquisition",
    slug="sampling-jitter",
    title="Sampling jitter: SNR and MFCC degradation",
    description=(
        "Sample a tone with Gaussian timing jitter from 0 to 0.5 sample periods; "
        "measure SNR, ENOB-equivalent and MFCC distance over seeded trials."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    frequency = float(config.get("frequency_hz", 300))
    sample_rate = float(config.get("sample_rate_hz", 4000))
    duration = float(config.get("duration_s", 0.25))
    fractions = [float(value) for value in config.get("jitter_fractions", [0.0])]
    trials = int(config.get("trials", 20))
    samples = int(round(duration * sample_rate))

    mfcc_config = MFCCConfig(
        sample_rate=sample_rate,
        frame_length=256,
        hop_length=128,
        n_fft=256,
        n_mels=26,
        n_mfcc=13,
    )
    clean = sample_sinusoid(frequency, sample_rate, samples)
    clean_features = mfcc(clean, mfcc_config, pad_end=True)

    rng = np.random.default_rng(context.seed)
    rows = []
    for fraction in fractions:
        jitter_std = fraction / sample_rate
        snr_values = []
        feature_errors = []
        for _ in range(trials):
            jittered = sample_sinusoid(
                frequency,
                sample_rate,
                samples,
                jitter_std=jitter_std,
                rng=rng,
            )
            if jitter_std == 0.0:
                snr_values.append(math.inf)
                feature_errors.append(0.0)
            else:
                snr_values.append(sine_snr_db(clean, jittered))
                features = mfcc(jittered, mfcc_config, pad_end=True)
                difference = features - clean_features
                feature_errors.append(
                    float(np.sqrt(np.mean(difference * difference)))
                )
        finite_snr = [value for value in snr_values if math.isfinite(value)]
        mean_snr = float(np.mean(finite_snr)) if finite_snr else None
        rows.append(
            {
                "jitter_fraction": fraction,
                "jitter_std_seconds": jitter_std,
                "jitter_std_microseconds": jitter_std * 1e6,
                "mean_snr_db": mean_snr,
                "mean_enob": enob_from_snr(mean_snr) if mean_snr is not None else None,
                "mfcc_rmse": float(np.mean(feature_errors)),
                "trials": trials,
            }
        )

    plotted = [row for row in rows if row["mean_snr_db"] is not None]
    snr_figure = plot_series(
        [row["jitter_fraction"] for row in plotted],
        {"SNR": [row["mean_snr_db"] for row in plotted]},
        context.figure_path("snr-vs-jitter.png"),
        title="Tone SNR versus sampling jitter (simulation)",
        xlabel="jitter standard deviation (fraction of sample period)",
        ylabel="SNR (dB)",
    )
    feature_figure = plot_series(
        [row["jitter_fraction"] for row in rows],
        {"MFCC RMSE": [row["mfcc_rmse"] for row in rows]},
        context.figure_path("mfcc-error-vs-jitter.png"),
        title="MFCC distance from the jitter-free tone",
        xlabel="jitter standard deviation (fraction of sample period)",
        ylabel="MFCC RMSE",
    )

    by_fraction = {row["jitter_fraction"]: row for row in rows}
    metrics = {
        "trials": {
            "value": trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "samples_per_signal": {
            "value": samples,
            "unit": "samples",
            "direction": "neutral",
        },
        "jitter_settings": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "snr_0_01": {
            "value": by_fraction[0.01]["mean_snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "snr_0_05": {
            "value": by_fraction[0.05]["mean_snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "snr_0_10": {
            "value": by_fraction[0.1]["mean_snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "snr_0_20": {
            "value": by_fraction[0.2]["mean_snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "snr_0_50": {
            "value": by_fraction[0.5]["mean_snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "mfcc_rmse_0_05": {
            "value": by_fraction[0.05]["mfcc_rmse"],
            "unit": "coefficient units",
            "direction": "lower",
        },
        "mfcc_rmse_0_10": {
            "value": by_fraction[0.1]["mfcc_rmse"],
            "unit": "coefficient units",
            "direction": "lower",
        },
        "mfcc_rmse_0_20": {
            "value": by_fraction[0.2]["mfcc_rmse"],
            "unit": "coefficient units",
            "direction": "lower",
        },
        "mfcc_rmse_0_50": {
            "value": by_fraction[0.5]["mfcc_rmse"],
            "unit": "coefficient units",
            "direction": "lower",
        },
    }

    notes = [
        "Jitter is independent zero-mean Gaussian timing error on each sample; the sample values are the sine evaluated at the jittered instants.",
        "The jitter fraction is sigma divided by the nominal sample period; 0.5 means 125 us at 4 kHz.",
        "SNR is measured in the time domain against the ideal sine at nominal sample instants, then averaged over 20 seeded trials.",
        "ENOB-equivalent applies (SNR - 1.76) / 6.02 to the jitter SNR; it is a converted SNR, not an ADC measurement.",
        "MFCC RMSE compares the 7x13 feature matrix with the jitter-free features; the extractor treats jittered samples as uniformly spaced.",
        "The zero-jitter row has infinite SNR and is reported as null; it is the reference, not a measurement point.",
        "Correlated clock phase noise, aperture jitter and sample-and-hold effects are not modelled.",
        "This is a signal-chain simulation, not a measurement of a specific clock, ADC or board.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[snr_figure, feature_figure],
        notes=notes,
        config={
            "frequency_hz": frequency,
            "sample_rate_hz": sample_rate,
            "duration_s": duration,
            "samples": samples,
            "jitter_fractions": fractions,
            "trials": trials,
            "mfcc": {
                "frame_length": mfcc_config.frame_length,
                "hop_length": mfcc_config.hop_length,
                "n_mels": mfcc_config.n_mels,
                "n_mfcc": mfcc_config.n_mfcc,
            },
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
