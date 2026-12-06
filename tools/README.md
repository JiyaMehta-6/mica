# Tools

User-facing utilities built on top of the experiment results and the shared
`src/mica` package. Each tool has a thin script here and a `mica` subcommand
with the same behaviour.

| Tool | `mica` command | Purpose | Status |
|---|---|---|---|
| `model_inspector.py` | `mica inspect PATH` | MICA `.npz` and ONNX metadata, layers, operators, digest | Implemented |
| `memory_estimator.py` | `mica estimate MODEL` | Parameter, activation and arena estimates at 4/8/16/32 bits | Implemented |
| `latency_analyzer.py` | `mica analyze PATH` | Count, mean, CV, min, P50/P90/P95/P99, max from JSON/CSV | Implemented |
| `power_analyzer.py` | `mica power ...` | Duty-cycle current, energy per cycle and battery life | Implemented |
| `report_generator.py` | `mica report` | Regenerate the experiment index (Markdown/JSON/CSV) | Implemented |
| `catalog` | `mica catalog` | Regenerate the shared model catalogue | Implemented |
| `serial-log-parser` | — | Board log ingestion into the result schema | Planned (hardware phase) |

The reusable logic lives in [`src/mica/toolkit.py`](../src/mica/toolkit.py);
the scripts only forward arguments.

## Examples

```bash
# Model metadata and layer breakdown
python tools/model_inspector.py shared/reference-models/image-tiny-cnn.npz

# INT8 parameter size and INT8 activation/arena estimate
python tools/memory_estimator.py image-tiny-cnn --bits 8

# Latency percentiles from an experiment result
python tools/latency_analyzer.py 12-latency-profiling/experiments/steady-state/results/latest.json

# 20 ms active every second, 200 mAh cell derated to 85%
python tools/power_analyzer.py --active-current 25 --sleep-current 0.02 \
  --active-ms 20 --period-ms 1000 --battery-mah 200 --derating 0.85

# Rebuild benchmarks/reports/experiment-index.{md,json} and metrics-index.csv
python tools/report_generator.py

# Rebuild benchmarks/models/model-catalog.json
python -m mica catalog
```

Every command also accepts `--json` where a machine-readable document is
useful. When the `mica` console script is not on `PATH`, use
`python -m mica <command>`.

## Design constraints

- Tools read committed result files and never modify an experiment result.
- Estimates are labelled `estimate`; the method field states the assumptions.
- Latency summaries report count and percentiles, not a single mean.
- Power estimates require the voltage, currents, durations and capacity to be
  supplied; nothing is hidden in a default.
- No network access at runtime.
- No dashboard or database; plain files, CSV and Markdown.
- The CLI is optional: each tool is runnable with the Python interpreter.
