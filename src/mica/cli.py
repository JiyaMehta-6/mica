"""MICA command-line interface.

The CLI is a thin discovery and execution layer. Domain logic lives in the
experiment modules; the CLI only resolves paths, checks the environment and
runs experiments as isolated subprocesses.

Commands implemented in the foundation release::

    mica list [--status STATUS] [--json]
    mica info DOMAIN
    mica run DOMAIN --experiment SLUG [--seed N] [--config PATH]
    mica doctor

Shared tools added in Phase 5::

    mica inspect PATH [--json]
    mica estimate MODEL [--bits N] [--alignment N] [--json]
    mica analyze PATH [--unit ms|us|ns] [--json]
    mica power ... [--json]
    mica report [--output DIR]
    mica catalog [--output PATH]
    mica verify
    mica benchmark [--domain SLUG] [--json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import __version__
from .paths import REPO_ROOT, relative_to_root
from .registry import DOMAINS, VALID_STATUSES, find_domain
from .results import TRACKED_PACKAGES, package_versions, scalar_metrics
from .toolkit import (
    inspect_model,
    latency_statistics,
    load_latency_file,
    memory_estimate,
    power_report,
    write_model_catalog,
    write_report,
)


def _domain_dir(directory: str) -> Path:
    return REPO_ROOT / directory


def _experiment_dirs(domain_directory: str) -> list[Path]:
    root = _domain_dir(domain_directory) / "experiments"
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if (path / "experiment.py").exists())


def _read_title(experiment_dir: Path) -> str:
    readme = experiment_dir / "README.md"
    if readme.exists():
        for line in readme.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return experiment_dir.name.replace("-", " ")


def _latest(experiment_dir: Path) -> dict | None:
    path = experiment_dir / "results" / "latest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cmd_list(args: argparse.Namespace) -> int:
    domains = [
        domain for domain in DOMAINS if args.status is None or domain.status == args.status
    ]
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "number": domain.number,
                        "slug": domain.slug,
                        "title": domain.title,
                        "status": domain.status,
                        "directory": domain.directory,
                    }
                    for domain in domains
                ],
                indent=2,
            )
        )
        return 0

    print(f"MICA {__version__} - {len(DOMAINS)} technical domains")
    print()
    print(f"{'ID':<4} {'DOMAIN':<34} {'STATUS':<20} EXPERIMENTS")
    print("-" * 78)
    for domain in domains:
        experiments = _experiment_dirs(domain.directory)
        implemented = sum(1 for experiment in experiments if _latest(experiment) is not None)
        print(
            f"{domain.number:<4} {domain.slug:<34} {domain.status:<20} "
            f"{implemented}/{len(experiments)} with results"
        )
    print()
    print("Status: planned < in-progress < implemented < hardware-validated")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    domain = find_domain(args.domain)
    if domain is None:
        print(f"error: unknown domain {args.domain!r}. Run 'mica list'.", file=sys.stderr)
        return 2

    print(f"{domain.number} - {domain.title}")
    print(f"Directory: {domain.directory}/")
    print(f"Status:    {domain.status}")
    print()
    print(domain.summary)
    print()

    experiments = _experiment_dirs(domain.directory)
    if not experiments:
        print("Experiments: none implemented yet.")
        return 0

    print("Experiments:")
    for experiment in experiments:
        latest = _latest(experiment)
        title = _read_title(experiment)
        print(f"  - {experiment.name}: {title}")
        if latest is None:
            print("      no recorded result")
            continue
        kind = latest.get("experiment", {}).get("kind", "?")
        timestamp = latest.get("timestamp_utc", "?")
        values = scalar_metrics(latest)
        shown = ", ".join(f"{name}={value:.4g}" for name, value in list(values.items())[:4])
        print(f"      {kind} | {timestamp} | {shown}")
    return 0


def _resolve_experiment(domain_directory: str, query: str) -> Path:
    experiments = _experiment_dirs(domain_directory)
    exact = [path for path in experiments if path.name == query]
    if exact:
        return exact[0]
    matches = [path for path in experiments if query.lower() in path.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"no experiment matching {query!r} in {domain_directory}")
    names = ", ".join(path.name for path in matches)
    raise ValueError(f"ambiguous experiment {query!r}; matches: {names}")


def cmd_run(args: argparse.Namespace) -> int:
    domain = find_domain(args.domain)
    if domain is None:
        print(f"error: unknown domain {args.domain!r}. Run 'mica list'.", file=sys.stderr)
        return 2

    try:
        experiment_dir = _resolve_experiment(domain.directory, args.experiment)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    command = [sys.executable, str(experiment_dir / "experiment.py")]
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    if args.config is not None:
        command.extend(["--config", str(args.config)])
    command.extend(args.extra)

    print(f"$ {' '.join(command)}")
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    return completed.returncode


def cmd_doctor(args: argparse.Namespace) -> int:
    print(f"MICA {__version__}")
    print(f"Repository root: {REPO_ROOT}")
    print(f"Python:          {sys.version.split()[0]} ({sys.executable})")
    print(f"Virtual env:     {'yes' if sys.prefix != sys.base_prefix else 'no'}")
    print()
    versions = package_versions()
    print("Tracked packages:")
    missing_core = []
    core = {"numpy", "pandas", "scipy", "scikit-learn", "matplotlib"}
    for name in TRACKED_PACKAGES:
        version = versions[name]
        marker = ""
        if version is None and name in core:
            marker = "  <-- required core dependency missing"
            missing_core.append(name)
        print(f"  {name:<14} {version or 'not installed'}{marker}")
    print()

    problems = []
    if sys.prefix == sys.base_prefix:
        problems.append("not running inside the project virtual environment")
    if missing_core:
        problems.append("missing core dependencies: " + ", ".join(missing_core))
    if not (REPO_ROOT / "pyproject.toml").exists():
        problems.append("pyproject.toml is missing")

    directories = [
        REPO_ROOT / "docs",
        REPO_ROOT / "shared",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "tools",
    ]
    missing_dirs = [relative_to_root(path) for path in directories if not path.exists()]
    if missing_dirs:
        problems.append("missing directories: " + ", ".join(missing_dirs))

    if problems:
        print("Problems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Environment looks usable.")
    return 0


def _print_json(document: dict) -> None:
    print(json.dumps(document, indent=2, sort_keys=False))


def cmd_inspect(args: argparse.Namespace) -> int:
    try:
        document = inspect_model(args.path)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(document)
        return 0
    print(f"{document['name']} ({document['format']})")
    print(f"  file:       {document['file_bytes']} bytes")
    print(f"  sha256:     {document['sha256']}")
    print(f"  parameters: {document['parameters']}")
    if "macs" in document:
        print(f"  MACs:       {document['macs']}")
    if "input_shape" in document:
        print(f"  input:      {document['input_shape']}")
        print(f"  output:     {document['output_shape']}")
    if "layers" in document:
        print("  layers:")
        for layer in document["layers"]:
            print(
                f"    [{layer['index']}] {layer['name']:<20} "
                f"{layer['type']:<18} params={layer['parameters']}"
            )
    if "operators" in document:
        print(f"  operators:  {', '.join(document['operators'])}")
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    try:
        document = memory_estimate(
            args.model, bits=args.bits, alignment=args.alignment
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(document)
        return 0
    print(f"Memory estimate for {document['source']}")
    print(f"  precision:          {document['precision_bits']} bits")
    print(f"  alignment:          {document['alignment_bytes']} bytes")
    print(f"  parameters:         {document['parameters']}")
    print(f"  MACs:               {document['macs']}")
    print(f"  parameter bytes:    {document['parameter_bytes']}")
    print(f"  activation peak:    {document['activation_peak_bytes']} bytes")
    print(f"  arena high water:   {document['arena_high_water_bytes']} bytes")
    print(f"  peak live:          {document['arena_peak_live_bytes']} bytes")
    print(f"  note: {document['method']}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    try:
        samples, unit = load_latency_file(args.path)
        summary = latency_statistics(samples, unit=args.unit or unit)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(summary)
        return 0
    print(f"Latency summary ({summary['count']} samples, input in {summary['source_unit']})")
    for key in (
        "mean_ms",
        "std_ms",
        "cv",
        "min_ms",
        "p50_ms",
        "p90_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
        "throughput_per_s",
    ):
        print(f"  {key:<18} {summary[key]:.6g}")
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    try:
        document = power_report(
            voltage_v=args.voltage,
            active_current_ma=args.active_current,
            sleep_current_ma=args.sleep_current,
            active_ms=args.active_ms,
            period_ms=args.period_ms,
            battery_capacity_mah=args.battery_mah,
            derating=args.derating,
            cutoff_fraction=args.cutoff_fraction,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(document)
        return 0
    print("Power and battery estimate")
    for key in (
        "active_power_mw",
        "average_current_ma",
        "active_fraction",
        "active_energy_mj",
        "sleep_energy_mj",
        "cycle_energy_mj",
        "battery_life_h",
        "battery_life_days",
        "inferences_per_day",
    ):
        print(f"  {key:<20} {document[key]:.6g}")
    print(f"  note: {document['method']}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    summary = write_report(args.output)
    print(f"Wrote {summary['experiments']} experiment rows")
    print(f"  markdown: {summary['markdown']}")
    print(f"  json:     {summary['json']}")
    print(f"  csv:      {summary['csv']}")
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    summary = write_model_catalog(args.output)
    print(f"Wrote {summary['models']} model entries to {summary['path']}")
    return 0


VALID_KINDS = ("desktop", "simulated-hardware", "hardware")


def _iter_experiments():
    for domain in DOMAINS:
        for experiment_dir in _experiment_dirs(domain.directory):
            yield domain, experiment_dir


def cmd_verify(args: argparse.Namespace) -> int:
    """Check that every committed experiment is complete and self-consistent."""
    total = 0
    with_results = 0
    problems: list[str] = []

    for domain, experiment_dir in _iter_experiments():
        total += 1
        where = relative_to_root(experiment_dir)
        for required in ("README.md", "experiment.py", "config.json"):
            if not (experiment_dir / required).exists():
                problems.append(f"{where}: missing {required}")

        results = experiment_dir / "results"
        latest = results / "latest.json"
        if not latest.exists():
            problems.append(f"{where}: missing results/latest.json")
            continue
        try:
            document = json.loads(latest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            problems.append(f"{where}: results/latest.json is not valid JSON ({error})")
            continue
        with_results += 1

        run_id = document.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            problems.append(f"{where}: result has no run_id")
        environment = document.get("environment") or {}
        kind = environment.get("kind")
        if kind not in VALID_KINDS:
            problems.append(f"{where}: environment.kind {kind!r} not in {VALID_KINDS}")
        if kind == "hardware":
            missing = [
                key for key in ("board", "clock_hz", "measurement_method")
                if not environment.get(key)
            ]
            if missing:
                problems.append(f"{where}: hardware result lacks provenance: {', '.join(missing)}")
        if not isinstance(document.get("metrics"), dict) or not document.get("metrics"):
            problems.append(f"{where}: result has no metrics")
        if not (results / "metrics.csv").exists():
            problems.append(f"{where}: missing results/metrics.csv")

        if isinstance(run_id, str) and run_id:
            run_copy = results / "runs" / f"{run_id}.json"
            if not run_copy.exists():
                problems.append(f"{where}: missing immutable copy for run {run_id}")
            else:
                try:
                    archived = json.loads(run_copy.read_text(encoding="utf-8"))
                except json.JSONDecodeError as error:
                    problems.append(f"{where}: run copy for {run_id} is invalid JSON ({error})")
                else:
                    if archived != document:
                        problems.append(
                            f"{where}: results/latest.json differs from run copy {run_id}"
                        )

    print(f"verified {total} experiments, {with_results} with committed results")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("all committed results are complete and self-consistent")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Aggregate the committed results into one table."""
    target = find_domain(args.domain) if args.domain else None
    if args.domain and target is None:
        print(f"error: unknown domain {args.domain!r}", file=sys.stderr)
        return 2

    rows: list[dict] = []
    missing: list[str] = []
    for domain, experiment_dir in _iter_experiments():
        if target is not None and domain.number != target.number:
            continue
        document = _latest(experiment_dir)
        if document is None:
            missing.append(relative_to_root(experiment_dir))
            continue
        metrics = document.get("metrics") or {}
        rows.append(
            {
                "domain": domain.slug,
                "experiment": experiment_dir.name,
                "kind": (document.get("environment") or {}).get("kind"),
                "run_id": document.get("run_id"),
                "metrics": len(metrics),
            }
        )

    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row["kind"] or "unknown"] = kinds.get(row["kind"] or "unknown", 0) + 1

    if args.json:
        print(
            json.dumps(
                {
                    "experiments": rows,
                    "counts_by_kind": kinds,
                    "without_results": missing,
                },
                indent=2,
            )
        )
        return 0

    print(f"{'domain':<30} {'experiment':<24} {'kind':<20} {'metrics':>7}  run")
    print("-" * 110)
    for row in rows:
        print(
            f"{row['domain']:<30} {row['experiment']:<24} {row['kind'] or '?':<20} "
            f"{row['metrics']:>7}  {row['run_id']}"
        )
    summary = ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items()))
    print(f"\n{len(rows)} experiments with results ({summary})")
    if missing:
        print(f"{len(missing)} without results: " + ", ".join(missing))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mica",
        description="MICA - embedded ML engineering reference and experiment runner.",
    )
    parser.add_argument("--version", action="version", version=f"MICA {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list the twenty domains")
    list_parser.add_argument("--status", choices=VALID_STATUSES, default=None)
    list_parser.add_argument("--json", action="store_true", help="machine-readable output")
    list_parser.set_defaults(func=cmd_list)

    info_parser = subparsers.add_parser("info", help="show a domain and its experiments")
    info_parser.add_argument("domain", help="domain number, slug or directory")
    info_parser.set_defaults(func=cmd_info)

    run_parser = subparsers.add_parser("run", help="run one experiment")
    run_parser.add_argument("domain", help="domain number, slug or directory")
    run_parser.add_argument("--experiment", required=True, help="experiment directory slug")
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument("--config", type=Path, default=None)
    run_parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="arguments after '--' are forwarded to the experiment",
    )
    run_parser.set_defaults(func=cmd_run)

    doctor_parser = subparsers.add_parser("doctor", help="check the local environment")
    doctor_parser.set_defaults(func=cmd_doctor)

    inspect_parser = subparsers.add_parser(
        "inspect", help="inspect a MICA .npz or ONNX model"
    )
    inspect_parser.add_argument("path", help="path to a model file")
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.set_defaults(func=cmd_inspect)

    estimate_parser = subparsers.add_parser(
        "estimate", help="estimate parameter, activation and arena memory"
    )
    estimate_parser.add_argument(
        "model", help="reference model name or path to a MICA .npz"
    )
    estimate_parser.add_argument("--bits", type=int, default=32, choices=[4, 8, 16, 32])
    estimate_parser.add_argument("--alignment", type=int, default=4)
    estimate_parser.add_argument("--json", action="store_true")
    estimate_parser.set_defaults(func=cmd_estimate)

    analyze_parser = subparsers.add_parser(
        "analyze", help="summarise latency samples from JSON or CSV"
    )
    analyze_parser.add_argument("path", help="JSON or CSV with latency samples")
    analyze_parser.add_argument("--unit", choices=["ms", "us", "ns"], default=None)
    analyze_parser.add_argument("--json", action="store_true")
    analyze_parser.set_defaults(func=cmd_analyze)

    power_parser = subparsers.add_parser(
        "power", help="estimate duty-cycle current and battery life"
    )
    power_parser.add_argument("--voltage", type=float, default=3.3)
    power_parser.add_argument("--active-current", type=float, required=True)
    power_parser.add_argument("--sleep-current", type=float, default=0.0)
    power_parser.add_argument("--active-ms", type=float, required=True)
    power_parser.add_argument("--period-ms", type=float, required=True)
    power_parser.add_argument("--battery-mah", type=float, required=True)
    power_parser.add_argument("--derating", type=float, default=1.0)
    power_parser.add_argument("--cutoff-fraction", type=float, default=0.0)
    power_parser.add_argument("--json", action="store_true")
    power_parser.set_defaults(func=cmd_power)

    report_parser = subparsers.add_parser(
        "report", help="regenerate the experiment index and metrics CSV"
    )
    report_parser.add_argument("--output", type=Path, default=None)
    report_parser.set_defaults(func=cmd_report)

    catalog_parser = subparsers.add_parser(
        "catalog", help="regenerate the shared model catalogue"
    )
    catalog_parser.add_argument("--output", type=Path, default=None)
    catalog_parser.set_defaults(func=cmd_catalog)

    verify_parser = subparsers.add_parser(
        "verify", help="check committed results for completeness and consistency"
    )
    verify_parser.set_defaults(func=cmd_verify)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="aggregate the committed results into one table"
    )
    benchmark_parser.add_argument("--domain", default=None, help="limit to one domain")
    benchmark_parser.add_argument("--json", action="store_true", help="machine-readable output")
    benchmark_parser.set_defaults(func=cmd_benchmark)
    return parser


def _normalize_run_argv(argv: list[str]) -> list[str]:
    """Accept ``mica run DOMAIN --experiment SLUG`` as documented.

    The run parser ends with an ``argparse.REMAINDER`` positional, which
    starts consuming at the first non-option token. When the domain is
    written first - the order used by every experiment README - the
    remainder swallows ``--experiment`` and parsing fails. Moving a leading
    domain behind the options keeps both orders working; everything after
    ``--`` is forwarded untouched.
    """
    if len(argv) < 2 or argv[0] != "run":
        return argv
    head = argv[1:]
    try:
        separator = head.index("--")
    except ValueError:
        separator = len(head)
    prefix, tail = head[:separator], head[separator:]
    if not prefix or prefix[0].startswith("-"):
        return argv
    return ["run", *prefix[1:], prefix[0], *tail]


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalize_run_argv(arguments))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
