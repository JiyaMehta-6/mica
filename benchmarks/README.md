# Benchmarks

Cross-experiment benchmark data, hardware profiles and generated reports.
Individual experiment results stay with their experiment; this directory holds
material that spans domains.

| Directory | Contents |
|---|---|
| `hardware/` | Board and host profiles used to interpret measurements |
| `models/` | Model catalogue with parameter counts and digests |
| `raw-results/` | Imported hardware/serial runs and local captures |
| `reports/` | Generated Markdown reports and aggregate tables |

## Rules

- Every aggregate names its source run IDs.
- Desktop, simulated and hardware rows are never combined without a `kind`
  column.
- Raw hardware captures are committed only when small and free of personal
  data; otherwise the parser and a manifest are committed.
- Reports are generated from committed results, not hand-assembled tables.
- A benchmark table without environment and iteration count is incomplete.

See [`docs/benchmark-methodology.md`](../docs/benchmark-methodology.md).
