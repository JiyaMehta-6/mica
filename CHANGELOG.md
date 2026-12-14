# Changelog

All notable changes to MICA are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] — 2026-12-14

The measured release: twenty domains, their experiments, and the tooling that
keeps the numbers honest.

### Added

- Twenty technical domains with 72 committed experiments. Each experiment has
  a README with method and analysis, a config with seeds, deterministic
  synthetic data, tests, `results/latest.json`, an immutable per-run copy, a
  metrics CSV and figures where they help.
- Shared package modules: quantisation, compression, robustness, statistics,
  adversarial fine-tuning and quantisation-aware training, on top of the
  foundation's experiment lifecycle, result schema and synthetic datasets.
- CLI additions: `mica verify` (completeness and consistency of every
  committed result, including hardware provenance when a hardware result
  exists) and `mica benchmark` (one table of every experiment, kind and run
  id, with `--domain` and `--json`).
- Reference models `sensor-mlp` (338 parameters, 18 sensor statistics) and
  `audio-mfcc-mlp` (8,067 parameters, 25×20 MFCC input) alongside
  `image-tiny-cnn`, with `mica.preprocessing.sensor_window_features`.
- Continuous integration (GitHub Actions) running the test suite, `mica
  verify` and the offline Markdown link check on every push, plus status
  badges in the README.
- `RESULTS.md`: twelve headline findings with run ids and measurement
  classes, and `docs/cheat-sheet.md`: "I want to know X" mapped to the
  experiment that answers it.
- `tools/check_links.py`: dependency-free relative-link checker over every
  Markdown file (external links are listed, never fetched).
- `docs/license-audit.md`: dependency licences read from installed package
  metadata; no copyleft in the tree.
- Two previously planned experiments: knowledge distillation into a compact
  student (Domain 04) and out-of-memory failure paths with a safe-state
  policy (Domain 06).

### Fixed

- Energy reported by `mica power` was 1000× off: milliwatt-milliseconds were
  written as millijoules. Fixed in the source (`mica.power`) and every
  Domain 13 result re-measured.
- `mica run DOMAIN --experiment SLUG` — the order documented in every
  experiment README — failed because `argparse.REMAINDER` swallowed the
  options after the domain. Both argument orders now work.
- The generated experiment index linked `../<domain>/` from
  `benchmarks/reports/`; links are now computed from the report's output
  directory and resolve.
- Metric name `transferred_pgd_accuracy_at_max_epsilon` renamed to
  `transferred_fgsm_accuracy_at_max_epsilon`; the transfer attack is FGSM.

## [0.1.0] — 2026-12-03

### Added

- Repository foundation: domain layout, documentation conventions, MIT license,
  contribution guide and roadmap.
- `mica` Python package with deterministic seeding, result schema, environment
  capture, latency statistics, synthetic datasets, golden-file helpers and
  headless plotting.
- Experiment lifecycle (`ExperimentSpec`, `RunOutput`, `ExperimentContext`) with
  JSON, per-run JSON and long-format CSV persistence.
- CLI foundation: `mica list`, `mica info`, `mica run`, `mica doctor`.
- Foundation test suite covering result persistence, hardware provenance,
  timing statistics, synthetic data, golden files and CLI discovery.
- Benchmark result JSON Schema and synthetic sample generation utility.
