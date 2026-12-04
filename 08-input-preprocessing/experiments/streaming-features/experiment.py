"""Compare batch and streaming MFCC extraction across chunk sizes.

A streaming extractor must carry the overlap between frames across chunk
boundaries. This experiment pushes each tone clip through the extractor in
fixed-size chunks and compares the concatenated features with the batch result.

It also runs a naive pipeline that computes MFCCs independently on each chunk,
which loses frames and cannot see the overlap. That is the failure mode the
stateful extractor exists to prevent.

Timing is a desktop measurement of this Python/NumPy implementation. The point
is the parity and frame accounting, not a throughput claim.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.datasets import load_sample_dataset
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.preprocessing import MFCCConfig, mfcc, stream_mfcc

SPEC = ExperimentSpec(
    domain="08-input-preprocessing",
    slug="streaming-features",
    title="Streaming MFCC parity across chunk sizes",
    description=(
        "Carry frame overlap across arbitrary chunks, compare with batch MFCC, "
        "quantify the frames lost by naive per-chunk extraction, and time both."
    ),
    kind="desktop",
    default_seed=2026,
)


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
    chunk_sizes = [int(value) for value in config.get("chunk_sizes", [100])]
    iterations = int(config.get("iterations", 40))
    warmup = int(config.get("warmup", 5))

    clips, _labels = load_sample_dataset("tone-clips")
    batch_features = [
        mfcc(clip, mfcc_config, pad_end=pad_end) for clip in clips
    ]
    batch_frames = int(sum(feature.shape[0] for feature in batch_features))

    rows = []
    for chunk_size in chunk_sizes:
        streamed = [
            stream_mfcc(clip, chunk_size, mfcc_config, pad_end=pad_end)
            for clip in clips
        ]
        streamed_frames = int(sum(feature.shape[0] for feature in streamed))
        differences = [
            float(np.max(np.abs(batch - stream)))
            for batch, stream in zip(batch_features, streamed)
            if batch.shape == stream.shape
        ]
        shape_matches = all(
            batch.shape == stream.shape
            for batch, stream in zip(batch_features, streamed)
        )
        max_difference = max(differences) if differences else None
        streamed_ns = measure_latency_ns(
            lambda: stream_mfcc(
                clips[0], chunk_size, mfcc_config, pad_end=pad_end
            ),
            iterations=iterations,
            warmup=warmup,
        )
        streamed_ms = summarize_latency_ms(streamed_ns)
        rows.append(
            {
                "kind": "streaming",
                "chunk_size": chunk_size,
                "total_frames": streamed_frames,
                "frames_per_clip": streamed_frames / len(clips),
                "shape_matches": shape_matches,
                "max_abs_diff_vs_batch": max_difference,
                "p50_ms": streamed_ms["p50_ms"],
                "p99_ms": streamed_ms["p99_ms"],
            }
        )

    # Naive per-chunk extraction: no state, so overlap is lost.
    naive_rows = []
    for chunk_size in [100, 500]:
        frames = 0
        for clip in clips:
            for start in range(0, len(clip), chunk_size):
                chunk = clip[start : start + chunk_size]
                frames += mfcc(chunk, mfcc_config, pad_end=False).shape[0]
        naive_rows.append(
            {
                "kind": "naive",
                "chunk_size": chunk_size,
                "total_frames": int(frames),
                "frame_retention": frames / max(1, batch_frames),
            }
        )

    batch_ns = measure_latency_ns(
        lambda: mfcc(clips[0], mfcc_config, pad_end=pad_end),
        iterations=iterations,
        warmup=warmup,
    )
    batch_ms = summarize_latency_ms(batch_ns)

    labels = ["batch"] + [f"chunk {row['chunk_size']}" for row in rows]
    values = [batch_ms["p50_ms"]] + [row["p50_ms"] for row in rows]
    figure = plot_bars(
        labels,
        values,
        context.figure_path("extraction-time.png"),
        title="Batch vs streaming MFCC time per clip (desktop)",
        ylabel="median latency (ms)",
    )

    by_chunk = {row["chunk_size"]: row for row in rows}
    naive_by_chunk = {row["chunk_size"]: row for row in naive_rows}
    all_parity = all(
        row["shape_matches"] and (row["max_abs_diff_vs_batch"] or 0.0) < 1e-9
        for row in rows
    )
    metrics = {
        "clips": {
            "value": int(len(clips)),
            "unit": "clips",
            "direction": "neutral",
        },
        "chunk_sizes": {
            "value": len(chunk_sizes),
            "unit": "chunk sizes",
            "direction": "neutral",
        },
        "batch_frames_per_clip": {
            "value": batch_features[0].shape[0],
            "unit": "frames",
            "direction": "neutral",
        },
        "batch_total_frames": {
            "value": batch_frames,
            "unit": "frames",
            "direction": "neutral",
        },
        "parity_pass": {
            "value": int(all_parity),
            "unit": "boolean",
            "direction": "higher",
        },
        "max_abs_diff": {
            "value": max(
                (row["max_abs_diff_vs_batch"] or 0.0) for row in rows
            ),
            "unit": "coefficient units",
            "direction": "lower",
        },
        "naive_retention_100": {
            "value": naive_by_chunk[100]["frame_retention"],
            "unit": "fraction",
            "direction": "higher",
        },
        "naive_retention_500": {
            "value": naive_by_chunk[500]["frame_retention"],
            "unit": "fraction",
            "direction": "higher",
        },
        "batch_p50_ms": {
            "value": batch_ms["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "streaming_p50_ms_100": {
            "value": by_chunk[100]["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "streaming_overhead_ratio_100": {
            "value": by_chunk[100]["p50_ms"] / max(batch_ms["p50_ms"], 1e-12),
            "unit": "ratio",
            "direction": "lower",
        },
    }
    for row in rows:
        metrics[f"chunk_{row['chunk_size']}_frames"] = {
            "value": row["total_frames"],
            "unit": "frames",
            "direction": "neutral",
        }
        metrics[f"chunk_{row['chunk_size']}_p50_ms"] = {
            "value": row["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        }

    notes = [
        "Batch and streaming use the same framing, window, mel filters and DCT; the only difference is how samples arrive.",
        "Streaming keeps frame_length - hop_length overlap samples between pushes, so features are identical to the batch path.",
        "The naive path computes MFCCs on each chunk independently with no overlap; it cannot see frames that cross a chunk boundary.",
        "Frames include one zero-padded final frame when pad_end is true; the batch and streaming paths apply the same rule.",
        "Timing is desktop Python/NumPy and includes per-push loop overhead; it is not an MCU streaming cost.",
        "The clips are synthetic tones, 1,000 samples at 4 kHz. No microphone, DMA, ring buffer or interrupt-driven capture is modelled.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows + naive_rows,
        artifacts=[figure],
        notes=notes,
        config={
            "sample_rate": mfcc_config.sample_rate,
            "frame_length": mfcc_config.frame_length,
            "hop_length": mfcc_config.hop_length,
            "n_fft": mfcc_config.n_fft,
            "n_mels": mfcc_config.n_mels,
            "n_mfcc": mfcc_config.n_mfcc,
            "pad_end": pad_end,
            "chunk_sizes": chunk_sizes,
            "iterations": iterations,
            "warmup": warmup,
            "dataset": "tone-clips",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
