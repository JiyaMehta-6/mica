# Raw Results

Imported captures that are not produced directly by a Python experiment:
serial logs from a board, logic-analyser exports, current traces, thermal logs.

## Policy

- Prefer committing the parser plus a small, anonymised sample over large traces.
- Every capture has a sidecar JSON manifest with board, clock, firmware commit,
  toolchain, date, operator and measurement method.
- Do not edit raw captures. Derived tables go to `benchmarks/reports/`.
- Personal paths, device serial numbers and hostnames are removed before commit.
- Large binary captures are excluded by `.gitignore`; publish a generation
  procedure instead.

## Layout

```text
raw-results/
├── <board>/<date>-<experiment>/
│   ├── manifest.json
│   ├── capture.csv
│   └── notes.md
```

## Status

No hardware captures are committed yet. Hardware-labelled results will appear
only after actual measurements with complete provenance.
