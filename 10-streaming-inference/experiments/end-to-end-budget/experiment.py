"""End-to-end frame budget for a streaming classifier on a target MCU.

This is the capstone: it connects streaming input, preprocessing, inference,
decision and power/energy accounting in one budget. Three questions are answered
together:

1. **Where does desktop time go?** Each pipeline stage is measured separately on
   the host, plus end-to-end latency for the full window ensemble and for
   cheaper paths.
2. **Does the design fit a target deadline?** An explicit cycle model maps the
   same stages onto a stated 16 MHz, one-MAC-per-30-cycles target. A seeded
   Monte Carlo adds compute jitter and occasional stalls to estimate deadline
   miss rates. These are `estimated_`/`simulated_` numbers, not measurements of
   a microcontroller.
3. **What happens when frames go missing?** A 30% frame-drop stream is evaluated
   with a full four-frame ensemble, a single-frame fallback, an adaptive policy
   that switches to the single-frame path when recent drops are high, and a
   cheap variance heuristic. Accuracy, coverage, estimated cycles and energy are
   reported for each path.

The host timing and the target model answer different questions and are never
mixed: `desktop_*` metrics are wall-clock on this machine, while `estimated_*`
and `simulated_*` metrics are model output under the assumptions in
``config.json``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_bars, plot_grouped_bars, plot_series
from mica.power import PowerState, battery_life_hours, duty_cycle_current, energy_mj
from mica.reference_models import load_reference_model
from mica.statistics import bootstrap_percentile_ci

SPEC = ExperimentSpec(
    domain="10-streaming-inference",
    slug="end-to-end-budget",
    title="End-to-end streaming budget: latency, deadline, energy and fallback",
    description=(
        "Measure desktop per-stage latency, estimate target cycles and energy, "
        "simulate deadline miss rates, and compare full, single-frame, adaptive "
        "and heuristic paths on a frame-drop stream."
    ),
    kind="desktop",
    default_seed=2026,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=1, keepdims=True)


def _variance_rule(frame: np.ndarray) -> tuple[int, float]:
    """Cheap orientation heuristic: compare row and column variance."""
    row_variance = float(np.var(frame.mean(axis=1)))
    column_variance = float(np.var(frame.mean(axis=0)))
    total = row_variance + column_variance + 1e-9
    if row_variance > 2.0 * column_variance:
        return 0, row_variance / total
    if column_variance > 2.0 * row_variance:
        return 1, column_variance / total
    return 2, 1.0 - abs(row_variance - column_variance) / total


@dataclass
class StreamData:
    frames: np.ndarray  # (n_frames, 8, 8) float32
    labels: np.ndarray
    drop_mask: np.ndarray


def _build_stream(x_test: np.ndarray, y_test: np.ndarray, *, repeat: int, drop_rate: float, seed: int) -> StreamData:
    # Group by label so the stream has contiguous runs, which is realistic for
    # a scene that persists across frames and makes holding behaviour visible.
    order = np.argsort(y_test, kind="stable")
    frames: list[np.ndarray] = []
    labels: list[int] = []
    for index in order:
        for _ in range(repeat):
            frames.append(x_test[index, 0])
            labels.append(int(y_test[index]))
    rng = np.random.default_rng(seed)
    drop_mask = rng.random(len(frames)) < drop_rate
    return StreamData(
        frames=np.stack(frames, axis=0).astype(np.float32),
        labels=np.array(labels, dtype=np.int64),
        drop_mask=drop_mask,
    )


def _evaluate_path(
    path: str,
    model,
    stream: StreamData,
    *,
    window_length: int,
    fallback_threshold: float,
    acceptance_threshold: float,
) -> dict:
    """Run one policy over the stream and return accuracy and cost counts."""
    recent: list[np.ndarray] = []
    predictions: list[int] = []
    confidences: list[float] = []
    fallbacks = 0
    last = stream.frames[0]
    for index, frame in enumerate(stream.frames):
        dropped = bool(stream.drop_mask[index])
        if dropped:
            frame = last
        last = frame
        recent.append(frame)
        recent = recent[-window_length:]
        window_drop_rate = float(
            np.mean(stream.drop_mask[max(0, index - window_length + 1) : index + 1])
        )

        if path == "rule":
            prediction, confidence = _variance_rule(frame)
        else:
            use_single = path == "single" or (
                path == "adaptive" and window_drop_rate > fallback_threshold
            )
            if path == "adaptive" and use_single:
                fallbacks += 1
            if use_single:
                logits = model.forward(frame[None, None, :, :], cache=False)
                probabilities = _softmax(logits)[0]
            else:
                batch = np.stack(recent, axis=0)[:, None, :, :]
                logits = model.forward(batch, cache=False)
                probabilities = _softmax(logits).mean(axis=0)
            prediction = int(np.argmax(probabilities))
            confidence = float(np.max(probabilities))

        predictions.append(prediction)
        confidences.append(confidence)

    predictions_array = np.array(predictions, dtype=np.int64)
    confidence_array = np.array(confidences, dtype=np.float64)
    accepted = confidence_array >= acceptance_threshold
    return {
        "accuracy": float(np.mean(predictions_array == stream.labels)),
        "coverage": float(np.mean(accepted)),
        "accepted_accuracy": float(
            np.mean(predictions_array[accepted] == stream.labels[accepted])
        )
        if np.any(accepted)
        else 0.0,
        "mean_confidence": float(np.mean(confidence_array)),
        "fallback_fraction": float(fallbacks / len(stream.frames)),
        "frames": int(len(stream.frames)),
        "correct": int(np.sum(predictions_array == stream.labels)),
    }


def _estimate_cycles(
    model,
    *,
    window_length: int,
    macs: int,
    layers: int,
    frequency_mhz: float,
    cycles_per_mac: float,
    layer_overhead_cycles: float,
    preprocess_cycles_per_pixel: float,
    acquire_cycles: float,
    decision_cycles: float,
    rule_fixed_cycles: float,
    rule_cycles_per_pixel: float,
    pixels: int,
) -> dict[str, dict]:
    inference = macs * cycles_per_mac + layers * layer_overhead_cycles
    preprocess = pixels * preprocess_cycles_per_pixel
    acquisition = acquire_cycles
    decision = decision_cycles
    rule = rule_fixed_cycles + pixels * rule_cycles_per_pixel

    def path(inference_count: float, *, heuristic: bool = False) -> dict:
        total = acquisition + preprocess + decision + (
            rule if heuristic else inference_count * inference
        )
        return {
            "acquire_cycles": float(acquisition),
            "preprocess_cycles": float(preprocess),
            "inference_cycles": float(0.0 if heuristic else inference_count * inference),
            "decision_cycles": float(decision),
            "total_cycles": float(total),
            "estimated_ms": float(total / (frequency_mhz * 1e6) * 1000.0),
        }

    return {
        "full": path(window_length),
        "single": path(1.0),
        "rule": path(0.0, heuristic=True),
        "inference_one_frame": path(1.0),
    }


def _simulate_deadline(
    cycles: dict,
    *,
    periods_ms: list[float],
    frequency_mhz: float,
    jitter_cv: float,
    stall_probability: float,
    stall_factor: float,
    frames: int,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = np.array(
        [
            cycles["total_cycles"] * np.exp(rng.normal(0.0, jitter_cv))
            for _ in range(frames)
        ],
        dtype=np.float64,
    )
    stalls = rng.random(frames) < stall_probability
    base[stalls] *= stall_factor
    rows = []
    for period in periods_ms:
        budget = frequency_mhz * 1e6 * period / 1000.0
        rows.append(
            {
                "period_ms": float(period),
                "budget_cycles": float(budget),
                "p50_cycles": float(np.percentile(base, 50.0)),
                "p99_cycles": float(np.percentile(base, 99.0)),
                "miss_rate": float(np.mean(base > budget)),
                "estimated_min_period_ms": float(
                    np.percentile(base, 99.0) / (frequency_mhz * 1e6) * 1000.0
                ),
                "simulated_frames": int(frames),
            }
        )
    return rows


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))
    window_length = int(config.get("window_length", 4))
    if window_length < 1:
        raise ValueError("window_length must be >= 1")
    drop_rate = float(config.get("drop_rate", 0.3))
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must lie in [0, 1)")
    fallback_threshold = float(config.get("fallback_threshold", 0.25))
    if not 0.0 <= fallback_threshold <= 1.0:
        raise ValueError("fallback_threshold must lie in [0, 1]")
    acceptance_threshold = float(config.get("acceptance_threshold", 0.9))
    if not 0.0 <= acceptance_threshold <= 1.0:
        raise ValueError("acceptance_threshold must lie in [0, 1]")

    images, labels = make_synthetic_images(
        int(config.get("n_per_class", 300)),
        noise=float(config.get("noise", 0.7)),
        seed=seed,
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )
    stream = _build_stream(
        x_test,
        y_test,
        repeat=int(config.get("repeat", 6)),
        drop_rate=drop_rate,
        seed=seed,
    )

    clean_logits = model.forward(x_test, cache=False)
    clean_accuracy = accuracy(np.argmax(clean_logits, axis=1), y_test)

    paths = ("full", "single", "adaptive", "rule")
    path_results = {
        path: _evaluate_path(
            path,
            model,
            stream,
            window_length=window_length,
            fallback_threshold=fallback_threshold,
            acceptance_threshold=acceptance_threshold,
        )
        for path in paths
    }

    # ---- measured desktop latency ------------------------------------------
    iterations = int(config.get("latency_iterations", 800))
    warmup = int(config.get("latency_warmup", 50))
    frame_u8 = (x_test[0, 0] * 255.0).astype(np.uint8)
    window_u8 = (x_test[:window_length, 0] * 255.0).astype(np.uint8)
    window_float = window_u8[:, None, :, :].astype(np.float32) / 255.0
    single_float = window_float[:1]
    logits_window = model.forward(window_float, cache=False)

    acquire_state = {"position": 0}
    ring = np.zeros((window_length, 8, 8), dtype=np.uint8)

    def acquire() -> None:
        ring[acquire_state["position"] % window_length] = frame_u8
        acquire_state["position"] += 1

    def preprocess_window() -> np.ndarray:
        return window_u8[:, None, :, :].astype(np.float32) / 255.0

    def inference_window() -> np.ndarray:
        return model.forward(window_float, cache=False)

    def inference_single() -> np.ndarray:
        return model.forward(single_float, cache=False)

    def decision_window() -> tuple[int, float]:
        probabilities = _softmax(logits_window).mean(axis=0)
        return int(np.argmax(probabilities)), float(np.max(probabilities))

    def rule_decision() -> tuple[int, float]:
        return _variance_rule(frame_u8.astype(np.float32) / 255.0)

    def full_end_to_end() -> tuple[int, float]:
        acquire()
        batch = preprocess_window()
        logits = model.forward(batch, cache=False)
        probabilities = _softmax(logits).mean(axis=0)
        return int(np.argmax(probabilities)), float(np.max(probabilities))

    def single_end_to_end() -> tuple[int, float]:
        acquire()
        batch = preprocess_window()[:1]
        logits = model.forward(batch, cache=False)
        probabilities = _softmax(logits)[0]
        return int(np.argmax(probabilities)), float(np.max(probabilities))

    fallback_pattern = (
        np.random.default_rng(seed + 1).random(iterations + warmup)
        < path_results["adaptive"]["fallback_fraction"]
    )
    adaptive_state = {"index": 0}

    def adaptive_end_to_end() -> tuple[int, float]:
        use_single = bool(fallback_pattern[adaptive_state["index"] % len(fallback_pattern)])
        adaptive_state["index"] += 1
        batch = preprocess_window()
        if use_single:
            batch = batch[:1]
        logits = model.forward(batch, cache=False)
        probabilities = _softmax(logits).mean(axis=0)
        return int(np.argmax(probabilities)), float(np.max(probabilities))

    def rule_end_to_end() -> tuple[int, float]:
        acquire()
        frame = frame_u8.astype(np.float32) / 255.0
        return _variance_rule(frame)

    stage_functions = {
        "acquire": acquire,
        "preprocess": preprocess_window,
        "inference_window": inference_window,
        "inference_single": inference_single,
        "decision": decision_window,
    }
    stage_summaries: dict[str, dict] = {}
    latency_measurements: list[dict] = []
    for stage, function in stage_functions.items():
        summary = summarize_latency_ms(
            measure_latency_ns(
                function,
                iterations=iterations,
                warmup=warmup,
                inner_loops=1,
            )
        )
        stage_summaries[stage] = summary
        latency_measurements.append(
            {
                "analysis": "desktop-stage-latency",
                "path": "full" if "window" in stage or stage == "decision" else stage,
                "stage": stage,
                "p50_ms": summary["p50_ms"],
                "p90_ms": summary["p90_ms"],
                "p99_ms": summary["p99_ms"],
                "mean_ms": summary["mean_ms"],
                "cv": summary["cv"],
                "samples": summary["count"],
            }
        )

    end_to_end_functions = {
        "full": full_end_to_end,
        "single": single_end_to_end,
        "adaptive": adaptive_end_to_end,
        "rule": rule_end_to_end,
    }
    e2e_summaries: dict[str, dict] = {}
    for path, function in end_to_end_functions.items():
        summary = summarize_latency_ms(
            measure_latency_ns(
                function,
                iterations=iterations,
                warmup=warmup,
                inner_loops=1,
            )
        )
        e2e_summaries[path] = summary
        latency_measurements.append(
            {
                "analysis": "desktop-end-to-end",
                "path": path,
                "stage": "end-to-end",
                "p50_ms": summary["p50_ms"],
                "p90_ms": summary["p90_ms"],
                "p99_ms": summary["p99_ms"],
                "mean_ms": summary["mean_ms"],
                "cv": summary["cv"],
                "samples": summary["count"],
            }
        )

    # An additional interval estimate for the noisiest tail: full end-to-end.
    full_samples = measure_latency_ns(
        full_end_to_end,
        iterations=iterations,
        warmup=warmup,
        inner_loops=1,
    )
    full_p99_interval = bootstrap_percentile_ci(
        full_samples,
        99.0,
        resamples=int(config.get("bootstrap_resamples", 1000)),
        seed=seed,
    )

    # ---- target cycle model -------------------------------------------------
    macs = int(model.macs()["total_macs"])
    layers = int(len(model.layers))
    frequency_mhz = float(config.get("target_frequency_mhz", 16.0))
    cycles_per_mac = float(config.get("target_cycles_per_mac", 30.0))
    layer_overhead = float(config.get("target_layer_overhead_cycles", 2000.0))
    preprocess_pixels = float(config.get("target_preprocess_cycles_per_pixel", 8.0))
    acquire_cycles = float(config.get("target_acquire_cycles", 400.0))
    decision_cycles = float(config.get("target_decision_cycles", 300.0))
    rule_fixed = float(config.get("target_rule_fixed_cycles", 200.0))
    rule_per_pixel = float(config.get("target_rule_cycles_per_pixel", 2.0))
    pixels = int(np.prod(x_test.shape[1:]))

    cycles = _estimate_cycles(
        model,
        window_length=window_length,
        macs=macs,
        layers=layers,
        frequency_mhz=frequency_mhz,
        cycles_per_mac=cycles_per_mac,
        layer_overhead_cycles=layer_overhead,
        preprocess_cycles_per_pixel=preprocess_pixels,
        acquire_cycles=acquire_cycles,
        decision_cycles=decision_cycles,
        rule_fixed_cycles=rule_fixed,
        rule_cycles_per_pixel=rule_per_pixel,
        pixels=pixels,
    )
    fallback_fraction = float(path_results["adaptive"]["fallback_fraction"])
    cycles["adaptive"] = {
        key: float(
            fallback_fraction * cycles["single"][key]
            + (1.0 - fallback_fraction) * cycles["full"][key]
        )
        for key in cycles["full"]
    }

    periods = [float(value) for value in config.get("periods_ms", [33.3, 50.0, 66.7, 100.0, 200.0])]
    if not periods or any(value <= 0.0 for value in periods):
        raise ValueError("periods_ms must be a non-empty list of positive values")
    if periods != sorted(periods):
        raise ValueError("periods_ms must be sorted ascending")
    if 100.0 not in periods:
        raise ValueError("periods_ms must include 100.0 for the reported operating point")

    jitter_cv = float(config.get("jitter_cv", 0.05))
    stall_probability = float(config.get("stall_probability", 0.02))
    stall_factor = float(config.get("stall_factor", 1.5))
    simulated_frames = int(config.get("simulated_frames", 5000))
    deadline_rows: dict[str, list[dict]] = {}
    deadline_measurements: list[dict] = []
    for path in paths:
        rows = _simulate_deadline(
            cycles[path],
            periods_ms=periods,
            frequency_mhz=frequency_mhz,
            jitter_cv=jitter_cv,
            stall_probability=stall_probability,
            stall_factor=stall_factor,
            frames=simulated_frames,
            seed=seed,
        )
        deadline_rows[path] = rows
        for row in rows:
            deadline_measurements.append(
                {
                    "analysis": "simulated-deadline",
                    "path": path,
                    "period_ms": row["period_ms"],
                    "budget_cycles": row["budget_cycles"],
                    "p50_cycles": row["p50_cycles"],
                    "p99_cycles": row["p99_cycles"],
                    "miss_rate": row["miss_rate"],
                    "estimated_min_period_ms": row["estimated_min_period_ms"],
                    "simulated_frames": row["simulated_frames"],
                }
            )

    # ---- energy and battery at a fixed feasible period ----------------------
    voltage = float(config.get("battery_voltage_v", 3.3))
    active_current = float(config.get("active_current_ma", 12.0))
    sleep_current = float(config.get("sleep_current_ma", 0.02))
    capacity_mah = float(config.get("battery_capacity_mah", 2000.0))
    derating = float(config.get("battery_derating", 0.8))
    operating_period = float(config.get("operating_period_ms", 200.0))
    active_state = PowerState("active", active_current, voltage)
    sleep_state = PowerState("sleep", sleep_current, voltage)

    path_rows: list[dict] = []
    for path in paths:
        estimated_ms = cycles[path]["estimated_ms"]
        active_ms = min(estimated_ms, operating_period)
        fraction = active_ms / operating_period
        average_current = duty_cycle_current(
            active_current,
            sleep_current,
            active_ms=active_ms,
            period_ms=operating_period,
        )
        energy_per_frame = energy_mj(voltage, active_current, active_ms)
        sleep_energy = energy_mj(
            voltage, sleep_current, operating_period - active_ms
        )
        life = battery_life_hours(
            capacity_mah, average_current, derating=derating
        )
        row = {
            "analysis": "path-summary",
            "path": path,
            "accuracy": path_results[path]["accuracy"],
            "coverage": path_results[path]["coverage"],
            "accepted_accuracy": path_results[path]["accepted_accuracy"],
            "mean_confidence": path_results[path]["mean_confidence"],
            "fallback_fraction": path_results[path]["fallback_fraction"],
            "estimated_cycles": cycles[path]["total_cycles"],
            "estimated_active_ms": estimated_ms,
            "estimated_inference_share": cycles[path]["inference_cycles"]
            / max(1.0, cycles[path]["total_cycles"]),
            "estimated_active_fraction_at_operating_period": fraction,
            "estimated_energy_mj": energy_per_frame + sleep_energy,
            "estimated_battery_life_hours": life,
            "desktop_e2e_p50_ms": e2e_summaries[path]["p50_ms"],
            "desktop_e2e_p99_ms": e2e_summaries[path]["p99_ms"],
            "frames": path_results[path]["frames"],
        }
        path_rows.append(row)

    # ---- figures ------------------------------------------------------------
    stage_labels = ["acquire", "preprocess", "inference", "decision"]
    stage_p50 = [
        stage_summaries["acquire"]["p50_ms"],
        stage_summaries["preprocess"]["p50_ms"],
        stage_summaries["inference_window"]["p50_ms"],
        stage_summaries["decision"]["p50_ms"],
    ]
    stage_p99 = [
        stage_summaries["acquire"]["p99_ms"],
        stage_summaries["preprocess"]["p99_ms"],
        stage_summaries["inference_window"]["p99_ms"],
        stage_summaries["decision"]["p99_ms"],
    ]
    artifacts = [
        plot_grouped_bars(
            stage_labels,
            {"P50": stage_p50, "P99": stage_p99},
            context.figure_path("desktop-stage-latency.png"),
            title="Desktop per-stage latency, four-frame window (host CPU)",
            ylabel="latency (ms)",
        ),
        plot_series(
            periods,
            {
                f"{path} miss rate": [row["miss_rate"] for row in deadline_rows[path]]
                for path in paths
            },
            context.figure_path("simulated-deadline-miss.png"),
            title="Simulated deadline miss rate on the 16 MHz cycle model",
            xlabel="frame period (ms)",
            ylabel="miss rate",
        ),
        plot_bars(
            [row["path"] for row in path_rows],
            [row["accuracy"] for row in path_rows],
            context.figure_path("path-accuracy.png"),
            title="Stream accuracy by fallback path (30% frame drops)",
            ylabel="accuracy",
            ylim=(0.0, 1.05),
        ),
        plot_bars(
            [row["path"] for row in path_rows],
            [row["estimated_cycles"] for row in path_rows],
            context.figure_path("estimated-cycles-by-path.png"),
            title="Estimated cycles per decision by path (16 MHz model)",
            ylabel="cycles",
        ),
        plot_bars(
            [row["path"] for row in path_rows],
            [deadline_rows[row["path"]][0]["estimated_min_period_ms"] for row in path_rows],
            context.figure_path("estimated-min-period.png"),
            title="Estimated P99 completion time per path (16 MHz model)",
            ylabel="estimated minimum period (ms)",
        ),
    ]

    operating_row = {
        row["path"]: row
        for row in path_rows
    }
    one_hundred = {
        path: next(row for row in deadline_rows[path] if row["period_ms"] == 100.0)
        for path in paths
        if any(row["period_ms"] == 100.0 for row in deadline_rows[path])
    }

    metrics = {
        "desktop_clean_accuracy": {
            "value": clean_accuracy,
            "unit": "ratio",
            "direction": "higher",
        },
        "desktop_full_pipeline_p50_ms": {
            "value": e2e_summaries["full"]["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "desktop_full_pipeline_p99_ms": {
            "value": e2e_summaries["full"]["p99_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "desktop_full_pipeline_p99_ci_low_ms": {
            "value": full_p99_interval["lower"] / 1_000_000.0,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "desktop_full_pipeline_p99_ci_high_ms": {
            "value": full_p99_interval["upper"] / 1_000_000.0,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "desktop_inference_share_of_p50": {
            "value": stage_summaries["inference_window"]["p50_ms"]
            / max(1e-12, e2e_summaries["full"]["p50_ms"]),
            "unit": "ratio",
            "direction": "lower",
        },
        "stream_frames": {
            "value": len(stream.frames),
            "unit": "frames",
            "direction": "neutral",
        },
        "stream_drop_rate": {
            "value": float(np.mean(stream.drop_mask)),
            "unit": "ratio",
            "direction": "neutral",
        },
        "fallback_fraction": {
            "value": fallback_fraction,
            "unit": "ratio",
            "direction": "lower",
        },
        "target_frequency_mhz": {
            "value": frequency_mhz,
            "unit": "MHz",
            "direction": "neutral",
        },
        "target_cycles_per_mac": {
            "value": cycles_per_mac,
            "unit": "cycles/MAC",
            "direction": "neutral",
        },
        "estimated_inference_cycles_one_frame": {
            "value": cycles["inference_one_frame"]["inference_cycles"],
            "unit": "cycles",
            "direction": "lower",
        },
        "estimated_cycles_full": {
            "value": cycles["full"]["total_cycles"],
            "unit": "cycles",
            "direction": "lower",
        },
        "estimated_cycles_single": {
            "value": cycles["single"]["total_cycles"],
            "unit": "cycles",
            "direction": "lower",
        },
        "estimated_cycles_adaptive": {
            "value": cycles["adaptive"]["total_cycles"],
            "unit": "cycles",
            "direction": "lower",
        },
        "estimated_cycles_rule": {
            "value": cycles["rule"]["total_cycles"],
            "unit": "cycles",
            "direction": "lower",
        },
        "estimated_min_period_full_ms": {
            "value": deadline_rows["full"][0]["estimated_min_period_ms"],
            "unit": "ms (estimated)",
            "direction": "lower",
        },
        "estimated_min_period_single_ms": {
            "value": deadline_rows["single"][0]["estimated_min_period_ms"],
            "unit": "ms (estimated)",
            "direction": "lower",
        },
        "estimated_min_period_adaptive_ms": {
            "value": deadline_rows["adaptive"][0]["estimated_min_period_ms"],
            "unit": "ms (estimated)",
            "direction": "lower",
        },
        "estimated_min_period_rule_ms": {
            "value": deadline_rows["rule"][0]["estimated_min_period_ms"],
            "unit": "ms (estimated)",
            "direction": "lower",
        },
        "simulated_miss_rate_full_100ms": {
            "value": one_hundred["full"]["miss_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "simulated_miss_rate_adaptive_100ms": {
            "value": one_hundred["adaptive"]["miss_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "simulated_miss_rate_single_100ms": {
            "value": one_hundred["single"]["miss_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "simulated_miss_rate_rule_100ms": {
            "value": one_hundred["rule"]["miss_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "estimated_energy_full_mj": {
            "value": operating_row["full"]["estimated_energy_mj"],
            "unit": "mJ (estimated)",
            "direction": "lower",
        },
        "estimated_energy_single_mj": {
            "value": operating_row["single"]["estimated_energy_mj"],
            "unit": "mJ (estimated)",
            "direction": "lower",
        },
        "estimated_energy_rule_mj": {
            "value": operating_row["rule"]["estimated_energy_mj"],
            "unit": "mJ (estimated)",
            "direction": "lower",
        },
        "estimated_battery_life_full_hours": {
            "value": operating_row["full"]["estimated_battery_life_hours"],
            "unit": "h (estimated)",
            "direction": "higher",
        },
        "estimated_battery_life_single_hours": {
            "value": operating_row["single"]["estimated_battery_life_hours"],
            "unit": "h (estimated)",
            "direction": "higher",
        },
        "operating_period_ms": {
            "value": operating_period,
            "unit": "ms",
            "direction": "neutral",
        },
        "paths": {
            "value": len(paths),
            "unit": "policies",
            "direction": "neutral",
        },
    }
    for path in paths:
        metrics[f"stream_accuracy_{path}"] = {
            "value": path_results[path]["accuracy"],
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"stream_coverage_{path}"] = {
            "value": path_results[path]["coverage"],
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"desktop_e2e_p99_{path}_ms"] = {
            "value": e2e_summaries[path]["p99_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        }

    notes = [
        "Desktop latency is wall-clock on a host CPU and must not be read as microcontroller timing.",
        "The target cycle model is an explicit estimate: 16 MHz, 30 cycles per MAC, 2,000 cycles per layer overhead, fixed acquire/preprocess/decision costs.",
        "Deadline miss rates come from a seeded Monte Carlo with 5% lognormal compute jitter and a 2% chance of a 1.5x stall; they are simulated, not measured.",
        "The stream repeats each held-out image six times so that temporal persistence is present; accuracy assumes the label is constant within a run.",
        "Frame drops are marked at 30% and replaced by the previous frame (hold-last); the drop mask is committed in the config for audit.",
        "The adaptive policy uses the single-frame path when the recent four-frame drop rate exceeds 0.25.",
        "The variance rule is a cheap task-specific heuristic, not a learned model; it is included as a fallback reference and outperforms the CNN on this synthetic orientation task.",
        "Accuracy and coverage are measured on a stream of correlated frames, so the effective sample size is closer to the number of distinct test images.",
        "Battery life is a duty-cycle estimate at a 200 ms period with a 2000 mAh cell derated to 0.8; no cell or board was measured.",
        f"Reference model: {metadata['sha256'][:16]}..., {macs} MACs, {len(x_test)} held-out images.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=latency_measurements + deadline_measurements + path_rows,
        artifacts=artifacts,
        notes=notes,
        config={
            "model": config.get("model", "image-tiny-cnn"),
            "reference_model_sha256": metadata["sha256"],
            "window_length": window_length,
            "stream_repeat": int(config.get("repeat", 6)),
            "drop_rate": drop_rate,
            "drop_mask": [int(value) for value in stream.drop_mask],
            "fallback_threshold": fallback_threshold,
            "acceptance_threshold": acceptance_threshold,
            "test_images": int(len(x_test)),
            "target_model": {
                "frequency_mhz": frequency_mhz,
                "cycles_per_mac": cycles_per_mac,
                "layer_overhead_cycles": layer_overhead,
                "preprocess_cycles_per_pixel": preprocess_pixels,
                "acquire_cycles": acquire_cycles,
                "decision_cycles": decision_cycles,
                "rule_fixed_cycles": rule_fixed,
                "rule_cycles_per_pixel": rule_per_pixel,
                "jitter_cv": jitter_cv,
                "stall_probability": stall_probability,
                "stall_factor": stall_factor,
                "simulated_frames": simulated_frames,
                "periods_ms": periods,
            },
            "battery_model": {
                "voltage_v": voltage,
                "active_current_ma": active_current,
                "sleep_current_ma": sleep_current,
                "capacity_mah": capacity_mah,
                "derating": derating,
                "operating_period_ms": operating_period,
            },
            "stage_cycles": cycles,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
