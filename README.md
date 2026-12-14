# cml-battery-simulation

Simulation study for the Causal Machine Learning course (Hertie School,
autumn 2026): can causal machine learning methods recover the effect
of a battery fleet on how well renewables are integrated into an
electricity market?

Battery dispatch and prices are determined at the same time, so a
regression of one on the other is biased. This project simulates an
electricity market calibrated to South Australia, in which the true
effect of the batteries is known, and compares how well different
estimators recover it.

**Outcomes** (`batsim/outcomes.py`). Primary: solar and wind capture
prices (output-weighted average price), curtailment, and renewable
revenue per MWh of available wind and solar output. Secondary: average price, evening
peak price and the share of hours with a negative price.

**Estimators** (`batsim/estimators/`), numbered by identification
strategy:

| | Estimator | Strategy |
|---|---|---|
| E1 | Naive regression | Selection on observables |
| E2a, E2b | Load-based machine learning: trees, spline | Reduced form |
| E3a, E3b | Learned supply stack: plain, shifted with committed capacity | Structural, from public outcomes |
| E4 | Bid-based re-clearing | Structural, from bids |
| E5 | Switchback experiment | Design-based benchmark, not feasible in practice |

Control-function variants of E2a and E2b remain in the code as a
robustness check but are not run by default.

## Contents

- [Setup](#setup)
- [Reproducing the paper](#reproducing-the-paper)
- [Data](#data)
- [Calibration](#calibration)
- [Running the study](#running-the-study)
- [Choosing the estimators' settings](#choosing-the-estimators-settings)
- [Figures](#figures)
- [Appendix tables](#appendix-tables)
- [Paper](#paper)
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
commit. Exact package versions are pinned in `uv.lock`.

## Reproducing the paper

The results the paper reports are committed in `results/`: every
replication of the main study, the group and marginal effects and the
tuning, with their summaries, tables and figures. Result files are
named with the configuration they were run with (`base_...` for
`config/base.yaml`) and a new run replaces them, so the paper, tables
and figures always read the latest results; earlier versions are in
the git history, and each run's metadata file records when it ran. The
results now committed are from the main study of 12 December 2026
(E2a and E2b rerun on 14 December 2026 with their tuned settings), the
group and marginal effects of 13 December 2026 and the tuning of
14 December 2026. A full rerun takes several hours, so
`scripts/run_all.py` runs the study in stages and can run any part of
it:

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

The stages are `data` (download and prepare the inputs; hours, and
left out unless named, since the processed inputs are committed),
`tune` (the estimators' settings), `simulate` (the Monte Carlo study,
the group and marginal effects of S0 and S6, and the realism checks)
and `outputs` (summaries rebuilt from the per-replication results,
tables, figures and the paper). A run with
`--estimators` replaces only those estimators' rows in the existing
results. Runs meant only for checking, such as `--quick`, write to
another folder (`--out`) so that they do not replace the results the
paper reads; the paper is rendered only from `results/`. `--dry-run`
prints the commands without running them.

## Data

Market data are published by the Australian Energy Market Operator
(AEMO) and used under its copyright permissions, which allow use for
any purpose with attribution
(https://aemo.com.au/privacy-and-legal-notices/copyright-permissions).
They are downloaded with NEMOSIS (UNSW Collaboration on Energy and
Environmental Markets, https://www.github.com/UNSW-CEEM/NEMOSIS).
AEMO's pre-dispatch forecasts are downloaded directly from the same
archive.

The processed hourly inputs are committed in `data/processed/`, so
the tests and the study run without downloading anything:

| File | Contents |
| --- | --- |
| `hourly_inputs.csv` | Hourly demand, interchange, wind and solar availability and dispatch, thermal and battery dispatch, and prices for South Australia, with the Victorian price, the limits on flows into and out of South Australia over its interconnectors, AEMO's day-ahead forecasts of demand and of wind and solar availability, the prices of reserve capacity (FCAS) to raise and to lower output, the capacity the batteries had enabled for reserves, and the registered capacity of thermal units generating (committed capacity) |
| `units.csv` | Each South Australian unit: its category (wind, solar, battery, thermal, other) and how it was classified, its maximum output and storage capacity, and its first and last dispatch in the data period |
| `coverage.csv` | Per month, the hours expected, the hours with all 12 five-minute intervals, and the share of hours missing for each series |
| `renewable_offers.csv` | For each sampled month, the available wind and solar output offered at each price in their bids |
| `thermal_offers.csv` | For each hour of the sampled months, the thermal capacity offered at or below 0, 100, 300, 1,000 and 5,000 AUD/MWh, and in total |

Only complete hours are kept in `hourly_inputs.csv`. AEMO's unit-level
dispatch archive for September 2025, as downloaded, ends at 04:00 on
30 September, so the remaining 20 hours of that day are dropped.
`coverage.csv` records the gap.

Downloading is only needed to rebuild the data from scratch:

1. Download AEMO's NEM Registration and Exemption List in a browser
   (AEMO's website blocks scripted downloads) from
   https://www.aemo.com.au/-/media/Files/Electricity/NEM/Participant_Information/NEM-Registration-and-Exemption-List.xls
   and save it as `data/raw/NEM-Registration-and-Exemption-List.xlsx`.
   It is linked from AEMO's registration page,
   https://aemo.com.au/en/energy-systems/electricity/national-electricity-market-nem/participate-in-the-market/registration.
2. Download the market data:

   ```bash
   uv sync --group data
   uv run python scripts/download_data.py
   ```

3. Rebuild the processed files from the extracts:

   ```bash
   uv run python scripts/prepare_inputs.py
   ```

Step 2 downloads several gigabytes into `data/raw/` (not under version
control) and can take hours. It can be interrupted and restarted;
tables already saved are skipped. Once the extracts are saved, the
NEMOSIS and forecast caches in `data/raw/nemosis/` and
`data/raw/predispatch/` can be deleted to free space.

## Calibration

The thermal offer stack is calibrated to the processed data at the
start of every run. The price curve it follows, fitted to the
data period, and how well each functional form reproduces
observed prices can be inspected with:

```bash
uv run python scripts/calibrate_supply_curve.py
```

This writes the fit statistics and coefficients to
`results/calibration/`.

The batteries' cost of cycling is fitted so that the simulated fleet
cycles as often as the real fleet did, with and without reserves:

```bash
uv run python scripts/calibrate_battery_cycling.py
uv run python scripts/calibrate_battery_cycling.py --reserves
```

How closely each scenario reproduces the real market, on the same
historical days, is checked with:

```bash
uv run python scripts/check_realism.py      # all scenarios, 8 periods each
```

This writes the comparison and the hourly price profiles to
`results/`. Statistics the calibration targets are marked.

## Running the study

```bash
uv run python scripts/run_montecarlo.py                 # scenario S0
uv run python scripts/run_montecarlo.py --scenario S3   # S0 to S6
uv run python scripts/run_montecarlo.py other.yaml --out results/
uv run python scripts/run_montecarlo.py --replications 10   # fewer
```

The scenarios are defined in `batsim/scenarios.py`: S0 is the base,
S1 to S5 each switch on one feature (thermal outages, price shocks,
thermal offers responding to residual demand, reserves, real
forecasts, a steeper supply curve), and S6 combines S1 to S4.

Each replication simulates 90 consecutive days starting on a random
date in the data period. Every simulated day is a historical day,
drawn from within 15 days of the same date in either year of the
data, with its demand, wind and solar availability and Victorian
price carried over together.

This writes three files to `results/`, named with the configuration
and the scenario (such as `base_S0`), replacing those of an earlier
run: every replication's true effect and estimates, a
summary of each estimator's bias, error and coverage, and the run's
metadata: hashes of the configuration and the hourly data, the seed,
the package version, and the calibrated market components, such as
the thermal offer stack. For the switchback benchmark, the column
`carryover_bias` records how much of its estimate comes from the
batteries' operation carrying over between blocks or anticipating the
next block.

`scripts/summarise_results.py` rebuilds every summary from the
per-replication files, so a change to how results are summarised needs
no new simulation. Besides bias, RMSE and coverage, each summary gives
the share of replications whose estimate lies above and below the true
effect, which shows whether an estimator errs in one direction.

To rerun only some estimators, keeping the other estimators' rows:

```bash
uv run python scripts/run_montecarlo.py --scenario S2 \
    --estimators switchback
```

This replaces the switchback rows in `results/base_S2_replications.csv.gz`,
rewrites its summary, and adds the update to its metadata.

## Choosing the estimators' settings

Settings that the source methods do not fix are chosen on replications
the study does not use: for the load-based machine learning estimators
(E2a, E2b), the size of the trees, the spline's knots and the shortest
supply regime; for the learned supply stack (E3), the window each daily
thermal curve is fitted on, its number of knots, and whether the hourly
supply shock is kept as a shift in price or in capacity.

```bash
uv run python scripts/tune_estimators.py --workers 4
```

This simulates 20 replications per scenario, numbered from 1000 so that
their seeds are never among the study's, applies every alternative to
the same data, and ranks each estimator's alternatives by root mean
squared error against the true effect in every scenario and outcome
(see `batsim/evaluation/tuning.py`). It writes every estimate and the
ranking to `results/`.

## Figures

```bash
uv run python scripts/plot_results.py
```

This draws the schematic of how offers and bids set the price with
and without batteries (`batsim/evaluation/schematic.py`) and the
study's six results figures from the result files whose names start
with `base_` (or another configuration's name, given as an argument)
and writes them as PNG files to
`results/figures/` (see `batsim/evaluation/figures.py`). It needs the
main study's summaries of all scenarios (S0 to S6) and, for S6, its
replications and the results of
`scripts/run_group_and_marginal.py --scenario S6`. The headlines
state the findings of the runs of 12 and 13 December 2026; check them
against any new run. Text is set in Times, to match the paper: Times
New Roman where installed, else the STIX font that ships with
matplotlib.

## Appendix tables

```bash
uv run python scripts/write_appendix_tables.py
```

This writes the appendix tables to `results/tables/`,
one CSV file per table with every number formatted as reported:
Tables A1 to A7 with every estimator's performance by outcome and
scenario, and Tables A8 and A9 with the group effects and fleet
scaling in S0 and S6 (see `batsim/evaluation/tables.py`). A text file
next to them holds the introductions, titles and notes. It needs the
main study's summaries of all scenarios and the results of
`scripts/run_group_and_marginal.py` for S0 and S6.

## Paper

The paper is written in Quarto (`paper/paper.qmd`, with its references
in `paper/references.bib` and the APA citation style in
`paper/apa.csl`) and rendered to `paper/paper.pdf`. It reads its
figures from `results/figures/paper/`, drawn without headlines and
footnotes because the paper's captions carry them:

```bash
uv run python scripts/plot_results.py --bare --out results/figures/paper
```

and builds Table A1 from `results/base_realism.csv` (see
`scripts/check_realism.py`). Rendering needs Quarto
(<https://quarto.org>) with a LaTeX installation
(`quarto install tinytex`) and the `paper` dependency group:

```bash
uv sync --group paper
uv run --group paper quarto render paper/paper.qmd
```

## Layout

| Folder | Content |
|---|---|
| `config/` | All model parameters (`base.yaml`, scenario overrides) |
| `src/batsim/` | The simulation and estimation package |
| `tests/` | Unit and integration tests |
| `scripts/` | Entry points: download and prepare data, calibrate, run the study |
| `paper/` | The paper: Quarto source, references and rendered PDF |
| `data/`, `results/` | Data and results; only the processed hourly data are under version control |
