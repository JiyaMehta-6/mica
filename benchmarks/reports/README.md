# Reports

Generated, reproducible reports. A report is a function of committed result
files, not a hand-written summary that drifts from the data.

## Planned outputs

| Report | Source | Status |
|---|---|---|
| Model architecture comparison | Domain 01 results | Planned |
| Quantisation error and accuracy | Domain 03 results | Planned |
| Compression trade-offs | Domain 04 results | Planned |
| Memory budget summary | Domain 06 estimates and measurements | Planned |
| Latency distribution summary | Domain 12 results | Planned |
| Full benchmark report | All published results | Planned |

## Rules

- Every report states the generation command and the run IDs used.
- Tables include measurement kind and environment summary.
- Estimates are marked `est.`; simulations are marked `sim.`.
- Regenerate rather than patch.
- Keep generated Markdown and plots small enough to review in a pull request.
