# cml-battery-simulation

Simulation study for the Causal Machine Learning course (Hertie School,
autumn 2026): can causal machine learning methods recover the effect
of a battery fleet on electricity prices and curtailment?

Battery dispatch and prices are determined at the same time, so a
regression of one on the other is biased. This project simulates an
electricity market calibrated to South Australia, in which the true
effect of the batteries is known, and compares how well different
estimators recover it.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync               # create the environment from uv.lock
uv run pytest         # run the tests
uv run ruff check .   # lint
uv run mypy src       # type check
```

Optional: `uv run pre-commit install` runs ruff and mypy before each
commit. Exact package versions are pinned in `uv.lock`.

## Running the study

```bash
uv run python scripts/run_montecarlo.py            # uses config/base.yaml
uv run python scripts/run_montecarlo.py other.yaml --out results/
```

This writes three files to `results/`, named with the date and the
configuration: every replication's true effect and estimates, a
summary of each estimator's bias, error and coverage, and the run's
metadata (configuration hash, seed, package version).

## Layout

| Folder | Content |
|---|---|
| `config/` | All model parameters (`base.yaml`, scenario overrides) |
| `src/batsim/` | The simulation and estimation package |
| `tests/` | Unit and integration tests |
| `scripts/` | Numbered entry points: download, calibrate, run |
| `notebooks/` | Exploration and figures |
| `data/`, `results/` | Generated files, not under version control |
