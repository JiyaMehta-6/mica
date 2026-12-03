# Architecture

MICA separates reusable infrastructure from domain experiments. The root-level
numbered directories are the public organisation of the project; the Python
package in `src/mica` is the shared implementation they all use.

## Design principles

1. **Experiments are isolated.** Each experiment owns its configuration,
   implementation, tests and results. Running one does not require running
   another.
2. **Shared code is earned.** A helper moves into `src/mica` when a second
   experiment needs it, not before.
3. **Results are data, not prose.** Every run produces a validated JSON
   document and tidy CSV rows. Prose interprets the data; it does not replace
   it.
4. **Measurement class is explicit.** `desktop`, `simulated-hardware` and
   `hardware` are different claims and are never conflated.
5. **No hidden services.** Experiments run offline. Optional packages are
   installed deliberately and documented.

## Layers

```text
┌─────────────────────────────────────────────────────────────┐
│ Domain directories (01-… to 20-…)                           │
│ README, experiments, analysis, references                   │
├─────────────────────────────────────────────────────────────┤
│ Shared tooling (tools/)                                     │
│ CLI, inspector, memory/latency/power analyzers, reports     │
├─────────────────────────────────────────────────────────────┤
│ Python package (src/mica/)                                  │
│ lifecycle · results · benchmarking · datasets · testing     │
├─────────────────────────────────────────────────────────────┤
│ Scientific stack (NumPy, pandas, SciPy, scikit-learn)       │
└─────────────────────────────────────────────────────────────┘
```

Domain directories are importable only as data locations; they are not Python
packages. This keeps experiment scripts independent and avoids a fragile
package hierarchy where a domain name contains a hyphen and a leading digit.

## Directory responsibilities

| Path | Responsibility |
|---|---|
| `src/mica/` | Reusable Python infrastructure |
| `docs/` | Cross-cutting documentation and policy |
| `NN-domain/` | Domain scope, experiments, analysis, references |
| `shared/` | Cross-domain data, models, schemas and C helpers |
| `tools/` | User-facing analysis and reporting utilities |
| `benchmarks/` | Hardware profiles, model catalogue, aggregates, reports |
| `examples/` | End-to-end applications combining domains |

## Experiment lifecycle

```text
experiment.py
   │  defines ExperimentSpec + run(context)
   ▼
mica.experiment.main
   │  parse args → load config.json → seed RNG
   ▼
run(context) -> RunOutput
   │  metrics, measurements, notes, artifacts
   ▼
mica.results.write_result
   ├── results/latest.json
   ├── results/runs/<run-id>.json
   └── results/metrics.csv
```

### `ExperimentSpec`

Declares the domain directory, slug, title, description, measurement class and
default seed. The measurement class is validated against
`desktop`, `simulated-hardware` and `hardware`.

### `ExperimentContext`

Provides the resolved seed, merged configuration, experiment directory, a
seeded NumPy generator and helpers for artefact paths under `results/`.

### `RunOutput`

The only return type accepted from `run`. It contains scalar metrics (with
units and direction), raw measurement rows, notes and artifact paths.

### Result document

The schema is documented in
[`shared/benchmark-schema/result.schema.json`](../shared/benchmark-schema/result.schema.json)
and versioned by `schema_version`.

```json
{
  "schema_version": "1.0",
  "run_id": "20261203T101500Z-a1b2c3d4",
  "timestamp_utc": "2026-12-03T10:15:00+00:00",
  "experiment": {
    "domain": "12-latency-profiling",
    "name": "steady-state",
    "title": "Steady-state latency distribution",
    "description": "…",
    "kind": "desktop"
  },
  "seed": 42,
  "config": {"iterations": 500},
  "environment": {
    "kind": "desktop",
    "platform": "…",
    "python_version": "3.14.7",
    "packages": {"numpy": "2.5.5", "tensorflow": null}
  },
  "metrics": {
    "p50_ms": {"value": 0.21, "unit": "ms", "direction": "lower"}
  },
  "measurements": [{"iteration": 0, "latency_ms": 0.22}],
  "artifacts": ["results/figures/latency.png"],
  "notes": ["Host timing only; not an MCU measurement."]
}
```

`metrics.csv` is long format so that runs with different metric sets can be
appended without schema churn:

```text
run_id,timestamp_utc,domain,experiment,kind,seed,metric,value,unit,direction
```

Only numeric scalar metrics are written to CSV. Structured values remain in
JSON.

## Reproducibility

- `mica.seeding.set_seed` seeds Python, NumPy and child-process hash
  randomisation.
- Synthetic datasets are generated from an explicit seed and are small enough
  to regenerate in seconds.
- `config.json` records parameters that affect results.
- Environment capture includes the Python executable, platform, CPU count and
  relevant package versions.
- Per-run JSON files are immutable; `latest.json` is the convenience pointer.

## Estimates versus measurements

Several domains need numbers that are not directly observable in Python, for
example peak SRAM use on a board. MICA names these explicitly:

- `estimated_*` metrics are model-derived and documented in the experiment.
- `measured_*` metrics come from an instrument or a documented runtime API.
- A peak activation estimate is not a tensor arena measurement.

The result document also records `environment.kind`, so an estimator run on a
desktop cannot be silently presented as firmware data.

## Adding a domain experiment

1. Create `<domain>/experiments/<slug>/`.
2. Add `README.md`, `experiment.py` and `config.json`.
3. Implement `run(context)` and return `RunOutput`.
4. Add tests under the experiment directory or `tests/`.
5. Run it; commit `results/latest.json`, `results/metrics.csv` and per-run JSON.
6. Update the domain README and `ROADMAP.md` status only when the work is
   complete.

## Trade-offs

- **Filesystem over a database.** Results are plain files: diffable, portable
  and reviewable. Aggregation is a separate concern handled by tooling.
- **No plugin framework.** Experiments are ordinary Python modules invoked by
  path. This is intentionally less magical and easier to debug.
- **NumPy references before vendor kernels.** Reference implementations make
  numerical claims checkable. Vendor kernels are mapped afterwards.
- **No global state.** Each experiment receives its own context, seed and
  output directory.
