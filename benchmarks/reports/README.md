# Reports

Generated, reproducible reports. A report is a function of committed result
files, not a hand-written summary that drifts from the data.

## Published outputs

Generated 2026-12-06 with `python -m mica report` from 62 committed
`results/latest.json` files.

| File | Contents |
|---|---|
| `experiment-index.md` | Human-readable index: experiment count and key metrics per domain |
| `experiment-index.json` | Machine-readable index with run IDs, metric values, units and directions |
| `metrics-index.csv` | One row per metric for spreadsheet or SQL import |

Every source row carries its measurement kind (`desktop`, `simulated-hardware`,
`hardware`), so aggregates cannot silently mix them.

## Regenerate

```bash
python -m mica report
# or
python tools/report_generator.py
```

Both write the three files above. The Markdown header records the generation
timestamp and count; the JSON records each experiment's committed `run_id`.

## Rules

- Every report states the generation command and the run IDs used.
- Tables include measurement kind; estimates and simulations are labelled.
- Regenerate rather than patch.
- Keep generated Markdown and plots small enough to review in a pull request.
- A report over stale `latest.json` files is stale too: re-run the experiment
  before regenerating if its code changed.
