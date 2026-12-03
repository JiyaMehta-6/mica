"""MICA command-line interface.

The CLI is a thin discovery and execution layer. Domain logic lives in the
experiment modules; the CLI only resolves paths, checks the environment and
runs experiments as isolated subprocesses.

Commands implemented in the foundation release::

    mica list [--status STATUS] [--json]
    mica info DOMAIN
    mica run DOMAIN --experiment SLUG [--seed N] [--config PATH]
    mica doctor

``mica benchmark`` and ``mica report`` are added once benchmark aggregation
and report templates are implemented.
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
