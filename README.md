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

## Layout

| Folder | Content |
|---|---|
| `config/` | All model parameters (`base.yaml`, scenario overrides) |
| `src/batsim/` | The simulation and estimation package |
| `tests/` | Unit and integration tests |
| `scripts/` | Numbered entry points: download, calibrate, run |
| `notebooks/` | Exploration and figures |
| `data/`, `results/` | Generated files, not under version control |
