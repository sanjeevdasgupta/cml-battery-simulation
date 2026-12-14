# Causal effect estimation of batteries in a simulated market

Simulation study for the Causal Machine Learning course (Hertie School,
Fall 2026): can causal machine learning methods recover the effect
of a battery fleet on how well renewables are integrated into an
electricity market?

Battery dispatch and prices are determined at the same time, so a
regression of one on the other is biased. This project simulates an
electricity market calibrated to South Australia, in which the true
effect of the batteries is known, and compares how well different
estimators recover it.

**Paper:** [dasgupta-final-project.pdf](paper/dasgupta-final-project.pdf),
with the full results in the
[Supplementary Material](paper/dasgupta-final-project-supplementary.pdf).

**Outcomes** (`batsim/outcomes.py`). Primary: solar and wind capture
prices (output-weighted average price), curtailment, and renewable
revenue per MWh of available wind and solar output. Secondary: average
price, evening peak price and the share of hours with a negative price.

**Estimators** (`batsim/estimators/`), numbered by identification
strategy:

| | Estimator | Strategy |
|---|---|---|
| E1 | Naive regression | Selection on observables |
| E2a, E2b | Load-based machine learning: trees, spline | Reduced form |
| E3a, E3b | Learned supply stack: plain, shifted with committed capacity | Structural, from public outcomes |
| E4 | Bid-based re-clearing | Structural, from bids |
| E5 | Switchback experiment | Design-based benchmark, not feasible in practice |

## Contents

- [Setup](#setup)
- [Reproducing the paper](#reproducing-the-paper)
- [Data](#data)
- [Layout](#layout)

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync               # create the environment from uv.lock
uv run pytest         # run the tests
uv run ruff check .   # lint
uv run mypy src       # type check
```

Optional: `uv run pre-commit install` runs ruff and mypy before each
commit. Exact package versions are pinned in `uv.lock`. Rendering the
paper also needs Quarto with LaTeX (see [`paper/`](paper/README.md)).

## Reproducing the paper

The results the paper reports are committed in `results/`: every
replication of the main study, the group and marginal effects and the
tuning, with their summaries, tables and figures. Result files are
named with the configuration they were run with (`base_...` for
`config/base.yaml`) and a new run replaces them, so the paper, tables
and figures always read the latest results. Earlier versions are in
the git history, and each run's metadata file records when it ran.
A full rerun takes several hours, so `scripts/run_all.py` runs the
study in stages and can run any part of it:

```bash
# Tables, figures and the paper from the committed results (a minute)
uv run --group paper python scripts/run_all.py --stages outputs

# Every stage with 3 replications per scenario, written to
# results/quick/, to check that the pipeline runs (about 40 minutes
# on two cores)
uv run python scripts/run_all.py --quick --workers 4

# The whole study as configured (several hours)
uv run --group paper python scripts/run_all.py --workers 4

# Part of it, for example one estimator in two scenarios
uv run python scripts/run_all.py --stages simulate --scenarios S0 S6 \
    --estimators bid_based --replications 20
```

The stages are `data` (download and prepare the inputs; takes hours,
and left out unless named, since the processed inputs are committed),
`tune` (the estimators' settings), `simulate` (the Monte Carlo study,
the group and marginal effects of S0 and S6, and the realism checks)
and `outputs` (summaries rebuilt from the per-replication results,
tables, figures, the paper and the Supplementary Material). A run with
`--estimators` replaces only those estimators' rows in the existing
results. Runs meant only for checking, such as `--quick`, write to
another folder (`--out`) so that they do not replace the results the
paper reads; the paper is rendered only from `results/`. `--dry-run`
prints the commands without running them.

Each stage calls one or more scripts in `scripts/`, which can also be
run on their own; [`scripts/README.md`](scripts/README.md) describes
them.

## Data

Market data are published by the Australian Energy Market Operator
(AEMO) and used under its copyright permissions, which allow use for
any purpose with attribution
(https://aemo.com.au/privacy-and-legal-notices/copyright-permissions).
They are downloaded with NEMOSIS (UNSW Collaboration on Energy and
Environmental Markets, https://www.github.com/UNSW-CEEM/NEMOSIS).

The processed hourly inputs are committed in `data/processed/`, so the
tests and the study run without downloading anything.
[`data/README.md`](data/README.md) describes each file and how to
rebuild them from scratch.

## Layout

| Folder | Content |
|---|---|
| `config/` | All model parameters (`base.yaml`) |
| [`data/`](data/README.md) | Raw downloads (not committed) and the processed inputs (committed) |
| `src/batsim/` | The package, in the order of the study (below) |
| [`scripts/`](scripts/README.md) | Entry points, one per step, and `run_all.py` to run them in order |
| `tests/` | Unit and integration tests |
| `results/` | Results the paper reports, with their figures and tables |
| [`paper/`](paper/README.md) | Paper and Supplementary Material: Quarto sources, references, PDFs |

The package follows the steps of the study:

| Module | Step |
|---|---|
| `batsim.data` | Download and prepare the AEMO market data |
| `batsim.calibration` | Calibrate supply, batteries and interconnectors to the data |
| `batsim.inputs`, `batsim.market`, `batsim.agents` | Building blocks of the simulated market: exogenous inputs, offers and clearing, battery operation |
| `batsim.simulation` | Data-generating mechanism: one simulated period, the scenarios, the true effects and the switchback experiment |
| `batsim.observe`, `batsim.outcomes` | What an analyst observes, and the outcomes computed from a market path |
| `batsim.estimators` | Estimators E1 to E5, which see only the observed data |
| `batsim.evaluation` | Monte Carlo study, group and marginal effects, tuning, realism checks and performance measures |
| `batsim.reporting` | Figures and tables of the paper and the Supplementary Material |
| `batsim.config`, `batsim.seeds`, `batsim.types` | Configuration, random seeds and array types shared by all steps |
