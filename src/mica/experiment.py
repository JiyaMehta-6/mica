"""Shared experiment lifecycle.

An experiment is a directory containing ``experiment.py``, ``README.md`` and
optionally ``config.json``. The module defines an :class:`ExperimentSpec` and a
``run(context)`` function, then delegates argument parsing, seeding, result
persistence and summary printing to :func:`main`.

Example
-------
>>> SPEC = ExperimentSpec(
...     domain="01-model-architecture",
...     slug="example",
...     title="Example experiment",
...     description="Demonstrates the lifecycle.",
... )
>>> def run(context):
...     return RunOutput(metrics={"value": 1})
>>> if __name__ == "__main__":
...     main(SPEC, run, __file__)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .results import MEASUREMENT_KINDS, write_result
from .seeding import set_seed


@dataclass(frozen=True)
class ExperimentSpec:
    """Identity and measurement class of an experiment."""

    domain: str
    slug: str
    title: str
    description: str = ""
    kind: str = "desktop"
    default_seed: int = 42

    def __post_init__(self) -> None:
        if self.kind not in MEASUREMENT_KINDS:
            raise ValueError(
                f"kind must be one of {MEASUREMENT_KINDS}, got {self.kind!r}"
            )
        if not self.domain or "/" in self.domain:
            raise ValueError("domain must be a top-level directory name, e.g. '03-quantization'")
        if not self.slug or "/" in self.slug:
            raise ValueError("slug must be a simple directory name")


@dataclass
class RunOutput:
    """Everything an experiment wants to publish."""

    metrics: dict[str, Any] = field(default_factory=dict)
    measurements: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentContext:
    """Runtime context passed to an experiment's ``run`` function."""

    seed: int
    config: dict[str, Any]
    experiment_dir: Path
    rng: np.random.Generator
    results_dir: Path

    def artifact_path(self, name: str, *, subdir: str = "artifacts") -> Path:
        """Return a path inside the experiment's results directory."""
        path = self.results_dir / subdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def figure_path(self, name: str) -> Path:
        return self.artifact_path(name, subdir="figures")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_config(experiment_dir: Path, override: Path | None) -> dict[str, Any]:
    config: dict[str, Any] = {}
    default_path = experiment_dir / "config.json"
    if default_path.exists():
        config.update(_read_json(default_path))
    if override is not None:
        config.update(_read_json(override))
    return config


def _print_summary(result: Mapping[str, Any]) -> None:
    experiment = result["experiment"]
    print()
    print(f"MICA {experiment['domain']} / {experiment['name']}")
    print(f"  {experiment['title']}")
    print(
        f"  measurement kind: {experiment['kind']} | seed: {result.get('seed')} "
        f"| run: {result['run_id']}"
    )
    metrics = result.get("metrics", {})
    if metrics:
        print("  metrics:")
        for name, metric in metrics.items():
            unit = f" {metric['unit']}" if metric.get("unit") else ""
            print(f"    {name:<32} {metric['value']!s:>14}{unit}")
    print(f"  result: results/latest.json")
    print()


def main(
    spec: ExperimentSpec,
    run_fn: Callable[[ExperimentContext], RunOutput],
    script_file: str | Path | None = None,
    argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run an experiment with the standard MICA lifecycle.

    ``script_file`` should be ``__file__`` from the experiment module. When it
    is omitted, the current working directory is used as the experiment
    directory, which is convenient for notebooks and tests.
    """
    parser = argparse.ArgumentParser(
        description=f"{spec.title} ({spec.domain}/{spec.slug})"
    )
    parser.add_argument("--seed", type=int, default=None, help="override the seed")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file merged over the experiment's config.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="test-only override for the results directory",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the summary")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if script_file is not None:
        experiment_dir = Path(script_file).resolve().parent
    else:
        experiment_dir = Path.cwd()

    config = _load_config(experiment_dir, args.config)
    seed = args.seed if args.seed is not None else int(config.get("seed", spec.default_seed))
    rng = set_seed(seed)

    results_dir = args.output if args.output is not None else experiment_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    context = ExperimentContext(
        seed=seed,
        config=config,
        experiment_dir=experiment_dir,
        rng=rng,
        results_dir=results_dir,
    )

    output = run_fn(context)
    if not isinstance(output, RunOutput):
        raise TypeError(
            f"{spec.slug}: run() must return RunOutput, got {type(output).__name__}"
        )

    merged_config = dict(config)
    merged_config.update(output.config)

    result = write_result(
        experiment_dir,
        domain=spec.domain,
        experiment=spec.slug,
        title=spec.title,
        description=spec.description,
        kind=spec.kind,
        config=merged_config,
        seed=seed,
        metrics=output.metrics,
        measurements=output.measurements,
        notes=output.notes,
        artifacts=output.artifacts,
        results_dir=results_dir,
    )

    if not args.quiet:
        _print_summary(result)
    return result


def run_module(spec: ExperimentSpec, module_globals: dict[str, Any]) -> None:
    """Convenience entry point for ``if __name__ == "__main__"`` blocks."""
    main(spec, module_globals["run"], module_globals.get("__file__"), argv=sys.argv[1:])
