# Tools

User-facing utilities built on top of the experiment results and the shared
`src/mica` package.

| Tool | Purpose | Status |
|---|---|---|
| `mica-cli` | `list`, `info`, `run`, `doctor`; later benchmark/report commands | Foundation implemented in `src/mica/cli.py` |
| `model-inspector` | ONNX/TFLite format ID, tensors, operators, size | Planned (Domain 02) |
| `memory-estimator` | Weight/activation/arena estimates with stated assumptions | Planned (Domain 06) |
| `latency-analyzer` | Percentiles, distributions, CSV/plots | Planned (Domain 12) |
| `power-analyzer` | Current integration, energy per inference, duty cycle | Planned (Domain 13) |
| `serial-log-parser` | Board log ingestion into the result schema | Planned (Phase 3) |
| `report-generator` | Markdown reports from result JSON | Planned (Phase 5) |

## Design constraints

- Tools read committed result files and never modify them.
- Every numeric output identifies its source run and measurement kind.
- No network access at runtime.
- No dashboard or database; plain files, CSV and Markdown.
- The CLI is optional: experiments remain runnable with the Python interpreter.

## Entry point

The `mica` console script is defined in `pyproject.toml` and implemented in
`src/mica/cli.py`. When the script is not on `PATH`, use
`python -m mica <command>`.

```bash
mica list
mica info quantization
mica run quantization --experiment int8-affine
mica doctor
```
