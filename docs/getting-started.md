# Getting Started

This guide takes you from a fresh checkout to a running experiment. MICA is
designed to work without a microcontroller; hardware is optional.

## 1. Prerequisites

- Python 3.14 (the repository is pinned to the interpreter in the existing
  `.venv`).
- Git.
- `uv` for dependency management (recommended; the environment may not contain
  `pip`).
- Optional: a C toolchain and a supported board for embedded experiments.

Check what you have:

```bash
python --version
uv --version
git --version
```

## 2. Use the existing environment

MICA expects the project virtual environment at `.venv/` in the repository
root. **Do not create a new environment.** If `.venv` is missing, stop and
restore the environment rather than replacing it.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m mica doctor
```

```bash
# POSIX
.venv/bin/python --version
.venv/bin/python -m mica doctor
```

`mica doctor` reports the interpreter, whether it is a virtual environment,
core dependency versions and missing directories. It does not modify anything.

If the environment has no `pip` module, that is expected for a `uv`-managed
environment. Use `uv pip`:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

On Windows:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

## 3. Install optional dependencies only when needed

The core stack is NumPy, pandas, Matplotlib, SciPy and scikit-learn. ONNX,
TensorFlow and PyTorch are separate because they are large and only some
experiments use them.

```bash
# Graph inspection experiments
uv pip install --python .venv/bin/python -r requirements-optional.txt

# Development tooling
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

Do not install every optional framework "just in case". The experiment README
states its dependencies.

## 4. Verify the installation

```bash
.venv/bin/python -m pytest
.venv/bin/python -m mica list
```

The foundation suite should pass. `mica list` shows all twenty domains and how
many experiments have recorded results.

## 5. Run an experiment

```bash
mica info quantization
mica run quantization --experiment int8-affine
```

If the console script is not available:

```bash
python -m mica run quantization --experiment int8-affine
```

Each experiment prints its metrics and writes `results/latest.json` plus a
per-run JSON file and a row set in `results/metrics.csv`.

Useful flags:

```bash
--seed 123        # override the experiment seed
--config my.json  # merge an alternative configuration over config.json
```

## 6. Read a result correctly

```json
{
  "experiment": {"domain": "03-quantization", "name": "int8-affine", "kind": "desktop"},
  "environment": {"kind": "desktop", "python_version": "3.14.7", "packages": {"numpy": "2.5.5"}},
  "config": {"seed": 42},
  "metrics": {"weight_mae": {"value": 0.0021, "unit": "abs", "direction": "lower"}}
}
```

Always check `environment.kind` before interpreting performance numbers. A
`desktop` result says nothing about latency or energy on a Cortex-M4. Memory
numbers labelled as estimates are not measurements. See
[`benchmark-methodology.md`](benchmark-methodology.md).

## 7. Reproduce and compare

- Check the whole repository is consistent first:
  `python -m mica verify` (required files, run copies, measurement kinds) and
  `python -m mica benchmark` for one table of every experiment.
- Use the committed `config.json` and seed.
- Run the same experiment at least three times before comparing small latency
  differences.
- Compare distributions (P50/P90/P99), not just means.
- Record machine load and power mode when timing on a laptop.
- Do not compare results produced with different measurement classes.

To check regression across runs, load `results/metrics.csv` with pandas:

```python
import pandas as pd

frame = pd.read_csv("03-quantization/experiments/int8-affine/results/metrics.csv")
print(frame.groupby("metric")["value"].describe())
```

## Troubleshooting

**`ModuleNotFoundError: mica`**
Run Python from the repository root, or install the editable package with
`uv pip install --python .venv/bin/python -e . --no-deps`. The environment
normally contains an editable `.pth` entry.

**`No module named pip`**
Use `uv pip` as shown above. Do not bootstrap pip globally.

**Matplotlib cannot open a display**
MICA forces the `Agg` backend for experiments. If a notebook imports pyplot
before MICA, set `MPLBACKEND=Agg` in that session.

**PowerShell blocks activation scripts**
You do not need to activate the environment. Invoke
`.\.venv\Scripts\python.exe` directly.

**Windows path length errors**
Keep the repository path reasonably short, or enable long paths. MICA writes
only inside the repository.

**Results differ between runs**
Check the seed and dependency versions in `environment.packages`. Timing
experiments will always vary; compare percentiles and confidence intervals.

**Hardware experiment is skipped**
Hardware tests are marked and skipped by default. Follow
[`hardware-setup.md`](hardware-setup.md) and pass the documented flag only when
the board is connected.

## Next steps

- Read [`architecture.md`](architecture.md) to understand the experiment
  lifecycle.
- Read [`experiment-guidelines.md`](experiment-guidelines.md) before adding an
  experiment.
- Browse `ROADMAP.md` for the implementation status.
