# Changelog

All notable changes to MICA are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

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
