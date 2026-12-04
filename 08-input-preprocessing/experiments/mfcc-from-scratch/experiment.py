"""Compute MFCCs from explicit FFT, mel and DCT steps, then validate them.

Two implementations are compared on the same tone clips:

- the vectorised path in ``mica.preprocessing`` (NumPy FFT, matrix mel bank,
  matrix DCT),
- a direct path in this file (explicit complex DFT, loop-built triangular
  filters, explicit cosine-sum DCT).

The direct path shares the band geometry and the same framing by construction;
it independently recomputes the transforms. Agreement therefore validates the
FFT and DCT implementation, not a second mel-scale definition.

The clips are synthetic tones from the committed sample set. Nearest-centroid
accuracy on mean MFCCs is a sanity check that the features separate the three
tone classes; it is not a speech recognition result.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import load_sample_dataset
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_heatmap
from mica.preprocessing import (
    MFCCConfig,
    dct_matrix,
    frame_signal,
    hamming_window,
    mel_filterbank,
    mfcc,
    power_spectrum,
)

SPEC = ExperimentSpec(
    domain="08-input-preprocessing",
    slug="mfcc-from-scratch",
    title="MFCC from scratch and direct-transform validation",
    description=(
        "Frame synthetic tones, compute FFT/mel/DCT features, validate against "
        "a direct DFT and cosine-sum implementation, and check class separation."
    ),
    kind="desktop",
    default_seed=2026,
)


def _direct_power_spectrum(frame: np.ndarray, n_fft: int) -> np.ndarray:
    """Explicit complex DFT power spectrum, without an FFT library."""
    length = frame.size
    bins = np.arange(n_fft // 2 + 1)
    times = np.arange(length)
    basis = np.exp(-2j * np.pi * np.outer(bins, times) / n_fft)
    return np.abs(frame @ basis.T) ** 2


def _direct_dct(values: np.ndarray, n_mfcc: int) -> np.ndarray:
    """Orthonormal DCT-II written as an explicit cosine sum."""
    count = values.size
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(count)[None, :]
    matrix = np.cos(np.pi * k * (2 * n + 1) / (2.0 * count))
    matrix[0] *= np.sqrt(1.0 / count)
    matrix[1:] *= np.sqrt(2.0 / count)
    return matrix @ values


def _direct_mel_filters(config: MFCCConfig) -> np.ndarray:
    """Loop-built triangular filters; same band geometry as the library path."""
    nyquist = config.sample_rate / 2.0
    upper = nyquist if config.fmax is None else config.fmax
    mel_points = np.linspace(
        2595.0 * np.log10(1.0 + config.fmin / 700.0),
        2595.0 * np.log10(1.0 + upper / 700.0),
        config.n_mels + 2,
    )
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    frequencies = np.fft.rfftfreq(config.n_fft, d=1.0 / config.sample_rate)
    filters = []
    for index in range(config.n_mels):
        lower, centre, higher = hz_points[index : index + 3]
        weights = []
        for frequency in frequencies:
            if frequency <= lower or frequency >= higher:
                weights.append(0.0)
            elif frequency <= centre:
                weights.append((frequency - lower) / (centre - lower))
            else:
                weights.append((higher - frequency) / (higher - centre))
        filters.append(weights)
    return np.asarray(filters, dtype=np.float64)


def _direct_mfcc(
    signal: np.ndarray, config: MFCCConfig, filters: np.ndarray, window: np.ndarray
) -> np.ndarray:
    frames = frame_signal(
        signal, config.frame_length, config.hop_length, pad_end=True
    )
    rows = []
    for frame in frames:
        spectrum = _direct_power_spectrum(frame.astype(np.float64) * window, config.n_fft)
        mel_energies = filters @ spectrum
        log_mel = np.log(np.maximum(mel_energies, config.eps))
        rows.append(_direct_dct(log_mel, config.n_mfcc))
    return np.asarray(rows, dtype=np.float64)


def run(context):
    config = context.config
    mfcc_config = MFCCConfig(
        sample_rate=float(config.get("sample_rate", 4000)),
        frame_length=int(config.get("frame_length", 256)),
        hop_length=int(config.get("hop_length", 128)),
        n_fft=int(config.get("n_fft", 256)),
        n_mels=int(config.get("n_mels", 26)),
        n_mfcc=int(config.get("n_mfcc", 13)),
    )
    pad_end = bool(config.get("pad_end", True))

    clips, labels = load_sample_dataset("tone-clips")
    window = hamming_window(mfcc_config.frame_length, periodic=True)
    library_filters = mel_filterbank(
        mfcc_config.sample_rate,
        mfcc_config.n_fft,
        mfcc_config.n_mels,
        fmin=mfcc_config.fmin,
        fmax=mfcc_config.fmax,
    )
    direct_filters = _direct_mel_filters(mfcc_config)
    filter_difference = float(np.max(np.abs(library_filters - direct_filters)))

    # Component checks on the first frame of the first clip.
    first_frames = frame_signal(
        clips[0], mfcc_config.frame_length, mfcc_config.hop_length, pad_end=pad_end
    )
    first_windowed = first_frames[0].astype(np.float64) * window
    fft_power = power_spectrum(first_windowed, mfcc_config.n_fft)
    direct_power = _direct_power_spectrum(first_windowed, mfcc_config.n_fft)
    spectrum_difference = float(np.max(np.abs(fft_power - direct_power)))

    log_mel = np.log(
        np.maximum(library_filters @ fft_power, mfcc_config.eps)
    )
    matrix_dct = dct_matrix(
        mfcc_config.n_mels, mfcc_config.n_mfcc, orthonormal=True
    ) @ log_mel
    direct_dct = _direct_dct(log_mel, mfcc_config.n_mfcc)
    dct_difference = float(np.max(np.abs(matrix_dct - direct_dct)))

    features = []
    direct_features = []
    for clip in clips:
        features.append(mfcc(clip, mfcc_config, pad_end=pad_end))
        direct_features.append(
            _direct_mfcc(clip, mfcc_config, direct_filters, window)
        )
    max_difference = max(
        float(np.max(np.abs(np.asarray(library) - np.asarray(direct))))
        for library, direct in zip(features, direct_features)
    )
    frames_per_clip = int(features[0].shape[0])
    feature_elements = int(features[0].size)

    # Nearest-centroid sanity check on mean MFCC over time.
    means = np.stack([feature.mean(axis=0) for feature in features], axis=0)
    classes = np.unique(labels)
    centroids = {
        int(label): means[labels == label].mean(axis=0) for label in classes
    }
    predictions = np.asarray(
        [
            min(centroids, key=lambda label: float(np.linalg.norm(row - centroids[label])))
            for row in means
        ]
    )
    accuracy = float(np.mean(predictions == labels))

    within_distances = [
        float(np.linalg.norm(row - centroids[int(label)]))
        for row, label in zip(means, labels)
    ]
    between_distances = [
        float(np.linalg.norm(centroids[int(a)] - centroids[int(b)]))
        for index, a in enumerate(classes)
        for b in classes[index + 1 :]
    ]
    within_mean = float(np.mean(within_distances))
    between_min = float(np.min(between_distances))

    heatmap = plot_heatmap(
        features[0].T,
        context.figure_path("mfcc-heatmap.png"),
        title=f"MFCC of a synthetic tone (class {int(labels[0])})",
        xlabel="frame",
        ylabel="cepstral coefficient",
        colorbar_label="coefficient value",
    )

    metrics = {
        "clips": {
            "value": int(len(clips)),
            "unit": "clips",
            "direction": "neutral",
        },
        "frames_per_clip": {
            "value": frames_per_clip,
            "unit": "frames",
            "direction": "neutral",
        },
        "feature_elements": {
            "value": feature_elements,
            "unit": "coefficients",
            "direction": "neutral",
        },
        "spectrum_max_abs_diff": {
            "value": spectrum_difference,
            "unit": "power units",
            "direction": "lower",
        },
        "dct_max_abs_diff": {
            "value": dct_difference,
            "unit": "coefficient units",
            "direction": "lower",
        },
        "filter_max_abs_diff": {
            "value": filter_difference,
            "unit": "gain",
            "direction": "lower",
        },
        "mfcc_max_abs_diff": {
            "value": max_difference,
            "unit": "coefficient units",
            "direction": "lower",
        },
        "validation_pass": {
            "value": int(max_difference < 1e-9 and spectrum_difference < 1e-9),
            "unit": "boolean",
            "direction": "higher",
        },
        "nearest_centroid_accuracy": {
            "value": accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "within_class_mean_distance": {
            "value": within_mean,
            "unit": "coefficient distance",
            "direction": "lower",
        },
        "between_class_min_distance": {
            "value": between_min,
            "unit": "coefficient distance",
            "direction": "higher",
        },
        "separation_ratio": {
            "value": between_min / max(within_mean, 1e-12),
            "unit": "ratio",
            "direction": "higher",
        },
    }
    for label in classes:
        metrics[f"class_{int(label)}_count"] = {
            "value": int(np.sum(labels == label)),
            "unit": "clips",
            "direction": "neutral",
        }

    measurements = [
        {
            "check": "fft_vs_direct_dft",
            "max_abs_diff": spectrum_difference,
        },
        {
            "check": "matrix_vs_direct_dct",
            "max_abs_diff": dct_difference,
        },
        {
            "check": "vectorised_vs_direct_mfcc",
            "max_abs_diff": max_difference,
            "clips": int(len(clips)),
        },
        {
            "check": "nearest_centroid",
            "accuracy": accuracy,
            "within_class_mean_distance": within_mean,
            "between_class_min_distance": between_min,
        },
    ]

    notes = [
        "Tone clips are the committed synthetic samples (3 classes, 8 clips each) and are not a speech corpus.",
        "The direct path uses an explicit complex DFT and cosine-sum DCT; the mel band geometry is shared by construction.",
        "Framing is 256 samples at 4 kHz (64 ms) with a 128-sample hop (32 ms); pad_end produces one zero-padded final frame.",
        "Features are 13 orthonormal DCT coefficients per frame; no deltas, cepstral mean normalisation or liftering is applied.",
        "Nearest-centroid accuracy uses the mean MFCC over frames as a single feature vector; it is a sanity check, not a classifier benchmark.",
        "The pipeline is float64 and runs on a desktop. No fixed-point MFCC, CMSIS-DSP or MCU implementation is measured.",
        "The sample rate is 4 kHz, so the 0-2 kHz band is narrow compared with speech at 16 kHz. Band edges and mel spacing are config-specific.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[heatmap],
        notes=notes,
        config={
            "sample_rate": mfcc_config.sample_rate,
            "frame_length": mfcc_config.frame_length,
            "hop_length": mfcc_config.hop_length,
            "n_fft": mfcc_config.n_fft,
            "n_mels": mfcc_config.n_mels,
            "n_mfcc": mfcc_config.n_mfcc,
            "pad_end": pad_end,
            "dataset": "tone-clips",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
