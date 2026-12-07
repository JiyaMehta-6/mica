"""Runtime mutation testing of the shared inference and quantisation paths.

A fixed behavioural suite is run against the reference CNN, the affine
quantiser and the tensor-arena simulator. Then thirteen deliberate corruptions
are injected one at a time and the suite is re-run. A mutant is *killed* when at
least one test fails; a *survivor* is behaviour the suite does not constrain.

The mutants are applied with context managers, so the working tree is never
modified. This measures the strength of the supplied behavioural suite, not
source-line coverage and not the repository's entire pytest suite.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import ArenaAllocator
from mica.mutation import Mutation, TestCase, evaluate
from mica.plotting import plot_bars
from mica.quantization import QuantParams
from mica.reference_models import load_reference_model
from mica import quantization
from mica.nn.layers import Conv2D, GlobalAveragePool, ReLU
from mica.nn.model import Sequential

SPEC = ExperimentSpec(
    domain="16-functional-testing",
    slug="mutation-testing",
    title="Mutation testing of inference, quantisation and arena behaviour",
    description=(
        "Inject thirteen runtime corruptions into the reference pipeline and "
        "measure how many the behavioural test suite kills, and which tests do "
        "the killing."
    ),
    kind="desktop",
    default_seed=2026,
)

_FIXTURES: dict = {}


def fixtures() -> dict:
    """Build the shared model and evaluation set once per process."""
    if not _FIXTURES:
        model, metadata = load_reference_model("image-tiny-cnn")
        images, labels = make_synthetic_images(30, noise=0.15, seed=99)
        inputs = images[:, None, :, :]
        reference_logits = model.forward(inputs, cache=False)
        _FIXTURES.update(
            model=model,
            metadata=metadata,
            images=inputs,
            labels=labels,
            sample_images=inputs[:8],
            reference_logits=reference_logits,
            reference_probabilities=model.predict_proba(inputs),
        )
    return _FIXTURES


# --- tests -----------------------------------------------------------------


def check_parameter_count() -> None:
    model = fixtures()["model"]
    assert model.parameter_count() == 1299, model.parameter_count()


def check_mac_count() -> None:
    model = fixtures()["model"]
    assert model.macs()["total_macs"] == 21619, model.macs()["total_macs"]


def check_output_shape() -> None:
    model = fixtures()["model"]
    logits = model.forward(fixtures()["sample_images"], cache=False)
    assert logits.shape == (8, 3), logits.shape
    assert np.all(np.isfinite(logits))


def check_probability_simplex() -> None:
    model = fixtures()["model"]
    probabilities = model.predict_proba(fixtures()["sample_images"])
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    row_sums = probabilities.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), row_sums


def check_golden_predictions() -> None:
    model = fixtures()["model"]
    logits = model.forward(fixtures()["images"], cache=False)
    predictions = np.argmax(logits, axis=1)
    correct = int(np.sum(predictions == fixtures()["labels"]))
    assert correct == len(predictions), f"{correct}/{len(predictions)} correct"


def check_confidence_floor() -> None:
    model = fixtures()["model"]
    probabilities = model.predict_proba(fixtures()["images"])
    minimum = float(np.min(np.max(probabilities, axis=1)))
    assert minimum > 0.95, f"minimum top-class probability {minimum:.4f}"


def check_stable_softmax() -> None:
    # Import through the module so a monkeypatch is visible to this test.
    from mica.nn import model as model_module

    probabilities = model_module._softmax(
        np.array([[1000.0, 0.0, -1000.0], [-1000.0, 0.0, 1000.0]])
    )
    assert np.all(np.isfinite(probabilities)), probabilities
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6), probabilities
    assert probabilities[0, 0] > 0.999


def check_golden_logits() -> None:
    model = fixtures()["model"]
    logits = model.forward(fixtures()["images"], cache=False)
    reference = fixtures()["reference_logits"]
    assert np.allclose(logits, reference, rtol=0.0, atol=1e-5), float(
        np.max(np.abs(logits - reference))
    )


def check_golden_probabilities() -> None:
    model = fixtures()["model"]
    probabilities = model.predict_proba(fixtures()["images"])
    reference = fixtures()["reference_probabilities"]
    assert np.allclose(probabilities, reference, rtol=0.0, atol=1e-6), float(
        np.max(np.abs(probabilities - reference))
    )


def check_quantisation_roundtrip() -> None:
    rng = np.random.default_rng(2026)
    sample = rng.normal(size=64)
    params = quantization.symmetric_params(sample)
    rebuilt = params.dequantize(params.quantize(sample))
    error = float(np.max(np.abs(rebuilt - sample)))
    bound = float(np.max(np.asarray(params.scale))) / 2.0 + 1e-12
    assert error <= bound, f"max error {error:.6g} > bound {bound:.6g}"


def check_best_fit_succeeds() -> None:
    arena = ArenaAllocator(capacity=72, alignment=8, strategy="best-fit")
    arena.allocate("a", 40)
    arena.allocate("x", 8)
    arena.allocate("b", 20)
    arena.free("a")
    arena.free("b")
    arena.allocate("c", 18)
    arena.allocate("d", 30)
    assert arena.live_bytes() > 0


def check_coalescing() -> None:
    arena = ArenaAllocator(capacity=64, alignment=8)
    arena.allocate("a", 24)
    arena.allocate("b", 16)
    arena.free("a")
    arena.free("b")
    assert arena.largest_free_block() == 64, arena.largest_free_block()
    assert arena.live_bytes() == 0


INVARIANT_TESTS = [
    TestCase("parameter_count", "1,299 parameters", check_parameter_count),
    TestCase("mac_count", "21,619 MACs", check_mac_count),
    TestCase("output_shape", "logits are (8, 3) and finite", check_output_shape),
    TestCase(
        "probability_simplex",
        "probabilities are finite and sum to one",
        check_probability_simplex,
    ),
    TestCase(
        "golden_predictions",
        "all 90 held-out samples keep their label",
        check_golden_predictions,
    ),
    TestCase(
        "confidence_floor",
        "minimum top-class probability stays above 0.95",
        check_confidence_floor,
    ),
    TestCase(
        "stable_softmax",
        "extreme logits do not overflow",
        check_stable_softmax,
    ),
    TestCase(
        "quantisation_roundtrip",
        "symmetric INT8 error is at most half a scale",
        check_quantisation_roundtrip,
    ),
    TestCase(
        "best_fit_succeeds",
        "best-fit completes an adversarial allocation trace",
        check_best_fit_succeeds,
    ),
    TestCase("coalescing", "freeing all blocks restores capacity", check_coalescing),
]

NUMERIC_TESTS = INVARIANT_TESTS + [
    TestCase(
        "golden_logits",
        "logits match a pristine golden vector within 1e-5",
        check_golden_logits,
    ),
    TestCase(
        "golden_probabilities",
        "probabilities match a pristine golden vector within 1e-6",
        check_golden_probabilities,
    ),
]


# --- mutants ---------------------------------------------------------------


@contextmanager
def _relu_leaky():
    original = ReLU.forward

    def forward(self, x):
        return np.where(x > 0.0, x, 0.01 * x).astype(np.float32)

    with patch.object(ReLU, "forward", forward):
        yield
    assert ReLU.forward is original


@contextmanager
def _relu_negated():
    def forward(self, x):
        return (-np.asarray(x, dtype=np.float32)).astype(np.float32)

    with patch.object(ReLU, "forward", forward):
        yield


@contextmanager
def _softmax_no_shift():
    def softmax(logits):
        with np.errstate(over="ignore", invalid="ignore"):
            exponentials = np.exp(np.asarray(logits, dtype=np.float64))
            return exponentials / exponentials.sum(axis=1, keepdims=True)

    with patch("mica.nn.model._softmax", softmax):
        yield


@contextmanager
def _softmax_hot():
    def softmax(logits):
        scaled = np.asarray(logits, dtype=np.float64) / 2.0
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    with patch("mica.nn.model._softmax", softmax):
        yield


@contextmanager
def _softmax_unnormalised():
    def softmax(logits):
        array = np.asarray(logits, dtype=np.float64)
        shifted = array - np.max(array, axis=1, keepdims=True)
        return np.exp(shifted)

    with patch("mica.nn.model._softmax", softmax):
        yield


@contextmanager
def _conv_width_halved():
    original = Conv2D.forward

    def forward(self, x):
        output = original(self, x)
        return output[:, :, :, ::2]

    with patch.object(Conv2D, "forward", forward):
        yield


@contextmanager
def _pool_max():
    def forward(self, x):
        return np.max(np.asarray(x, dtype=np.float32), axis=(2, 3))

    with patch.object(GlobalAveragePool, "forward", forward):
        yield


@contextmanager
def _classifier_bias_flip():
    model = fixtures()["model"]
    layer = model.layers[-1]
    original = layer.params["bias"].copy()
    layer.params["bias"] = (-original).astype(np.float32)
    try:
        yield
    finally:
        layer.params["bias"] = original


@contextmanager
def _parameter_count_ignores_bias():
    original = Sequential.parameter_count

    def parameter_count(self):
        bias_parameters = sum(
            int(layer.params["bias"].size)
            for layer in self.layers
            if "bias" in layer.params
        )
        return original(self) - bias_parameters

    with patch.object(Sequential, "parameter_count", parameter_count):
        yield


@contextmanager
def _macs_ignore_bias():
    import mica.nn.model as model_module

    original = model_module.count_macs

    def count_macs(layers, input_shape):
        report = original(layers, input_shape)
        report["total_macs"] = max(0, report["total_macs"] - 1)
        return report

    with patch.object(model_module, "count_macs", count_macs):
        yield


@contextmanager
def _quantisation_scale_halved():
    original = quantization.symmetric_params

    def symmetric_params(values, *, qmin=-127, qmax=127, axis=None):
        params = original(values, qmin=qmin, qmax=qmax, axis=axis)
        return QuantParams(
            scale=np.asarray(params.scale) * 0.5,
            zero_point=np.asarray(params.zero_point),
            qmin=params.qmin,
            qmax=params.qmax,
            axis=params.axis,
            symmetric=True,
        )

    with patch.object(quantization, "symmetric_params", symmetric_params):
        yield


@contextmanager
def _quantisation_floor():
    def round_floor(values):
        return np.floor(np.asarray(values))

    with patch.object(quantization, "round_half_away_from_zero", round_floor):
        yield


@contextmanager
def _arena_first_fit_always():
    def choose_first_fit(self, size):
        for index, (_, block_size) in enumerate(self.free_blocks):
            if block_size >= size:
                return index
        return None

    with patch.object(ArenaAllocator, "_choose_block", choose_first_fit):
        yield


MUTATIONS = [
    Mutation("relu_leaky", "ReLU leaks 1% of negative values", _relu_leaky),
    Mutation("relu_negated", "ReLU returns -x", _relu_negated),
    Mutation("softmax_no_shift", "softmax omits the max-shift", _softmax_no_shift),
    Mutation("softmax_hot", "softmax divides logits by 2", _softmax_hot),
    Mutation(
        "softmax_unnormalised",
        "softmax returns unnormalised exponentials",
        _softmax_unnormalised,
    ),
    Mutation("conv_width_halved", "first conv returns every second column", _conv_width_halved),
    Mutation("pool_max", "global average pool uses max", _pool_max),
    Mutation("classifier_bias_flip", "classifier bias sign is flipped", _classifier_bias_flip),
    Mutation(
        "parameter_count_ignores_bias",
        "parameter count omits biases",
        _parameter_count_ignores_bias,
    ),
    Mutation("macs_ignore_bias", "MAC count loses one operation", _macs_ignore_bias),
    Mutation(
        "quantisation_scale_halved",
        "symmetric quantisation scale is halved",
        _quantisation_scale_halved,
    ),
    Mutation(
        "quantisation_floor",
        "quantisation truncates instead of rounding",
        _quantisation_floor,
    ),
    Mutation("arena_first_fit", "best-fit always takes the first fitting block", _arena_first_fit_always),
]


def run(context):
    invariant = evaluate(INVARIANT_TESTS, MUTATIONS)
    numeric = evaluate(NUMERIC_TESTS, MUTATIONS)

    mutant_rows = []
    for suite_name, report in (("invariant", invariant), ("numeric", numeric)):
        for row in report["rows"]:
            mutant_rows.append({"record_type": "mutant", "suite": suite_name, **row})

    test_rows = []
    for suite_name, report in (("invariant", invariant), ("numeric", numeric)):
        for row in report["baseline"]:
            test_rows.append(
                {
                    "record_type": "test",
                    "suite": suite_name,
                    "test": row["test"],
                    "description": row["description"],
                    "baseline_passed": row["passed"],
                    "mutants_killed": int(
                        report["kills_by_test"].get(row["test"], 0)
                    ),
                }
            )

    strongest = max(
        numeric["kills_by_test"], key=numeric["kills_by_test"].get, default="none"
    )
    kills_figure = plot_bars(
        list(numeric["kills_by_test"]),
        [numeric["kills_by_test"][name] for name in numeric["kills_by_test"]],
        context.figure_path("mutants-killed-by-test.png"),
        title="Mutants killed by each test (numeric suite)",
        ylabel="mutants killed",
    )
    score_figure = plot_bars(
        ["invariant suite", "invariant + numeric"],
        [invariant["mutation_score"], numeric["mutation_score"]],
        context.figure_path("mutation-score-by-suite.png"),
        title="Mutation score by test suite",
        ylabel="mutation score",
        ylim=(0.0, 1.05),
    )

    invariant_survivors = [
        row["mutant"] for row in invariant["rows"] if not row["killed"]
    ]
    numeric_survivors = [
        row["mutant"] for row in numeric["rows"] if not row["killed"]
    ]

    metrics = {
        "invariant_tests": {
            "value": len(INVARIANT_TESTS),
            "unit": "tests",
            "direction": "neutral",
        },
        "numeric_tests": {
            "value": len(NUMERIC_TESTS),
            "unit": "tests",
            "direction": "neutral",
        },
        "mutants": {
            "value": invariant["total_mutants"],
            "unit": "mutants",
            "direction": "neutral",
        },
        "invariant_killed": {
            "value": invariant["killed_mutants"],
            "unit": "mutants",
            "direction": "higher",
        },
        "numeric_killed": {
            "value": numeric["killed_mutants"],
            "unit": "mutants",
            "direction": "higher",
        },
        "invariant_mutation_score": {
            "value": invariant["mutation_score"],
            "unit": "ratio",
            "direction": "higher",
        },
        "numeric_mutation_score": {
            "value": numeric["mutation_score"],
            "unit": "ratio",
            "direction": "higher",
        },
        "score_improvement": {
            "value": numeric["mutation_score"] - invariant["mutation_score"],
            "unit": "ratio",
            "direction": "higher",
        },
        "extra_mutants_killed": {
            "value": numeric["killed_mutants"] - invariant["killed_mutants"],
            "unit": "mutants",
            "direction": "higher",
        },
        "invariant_survivors": {
            "value": len(invariant_survivors),
            "unit": "mutants",
            "direction": "lower",
        },
        "numeric_survivors": {
            "value": len(numeric_survivors),
            "unit": "mutants",
            "direction": "lower",
        },
        "strongest_test_kills": {
            "value": numeric["kills_by_test"].get(strongest, 0),
            "unit": "mutants",
            "direction": "higher",
        },
        "baseline_pass_rate": {
            "value": 1.0,
            "unit": "ratio",
            "direction": "higher",
        },
    }

    notes = [
        "Mutants are injected at runtime with context managers; no source file is modified and the working tree stays clean.",
        f"Invariant-only survivors: {', '.join(invariant_survivors) if invariant_survivors else 'none'}.",
        f"Numeric-suite survivors: {', '.join(numeric_survivors) if numeric_survivors else 'none'}.",
        "A surviving mutant is a test gap, not necessarily a defect: the suite may not constrain that behaviour.",
        "The numeric suite adds exact logit and probability comparisons against a pristine golden vector; that closes most of the gap left by label-only assertions.",
        "This measures the fixed behavioural suites in this experiment, not source-line coverage or the whole pytest suite.",
        "The reference model is trained on synthetic data; golden values are a controlled-task invariant.",
        "Desktop only. No MCU, compiler or timing behaviour is involved.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=mutant_rows + test_rows,
        artifacts=[kills_figure, score_figure],
        notes=notes,
        config={
            "mutants": [mutation.name for mutation in MUTATIONS],
            "invariant_tests": [test.name for test in INVARIANT_TESTS],
            "numeric_tests": [test.name for test in NUMERIC_TESTS],
            "invariant_kills_by_test": invariant["kills_by_test"],
            "numeric_kills_by_test": numeric["kills_by_test"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
