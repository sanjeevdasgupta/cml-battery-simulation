# Scripts

Each script runs one step of the study, in the order below.
`run_all.py` runs them in that order (see the
[main README](../README.md#reproducing-the-paper)), so they only need
to be run on their own to repeat or inspect one step. All commands run
from the root of the repository. Scripts that simulate take a
configuration file as an optional first argument (default
`config/base.yaml`) and name their result files with it, such as
`base_S0`, replacing those of an earlier run. Scripts that read results
take the configuration's name instead (default `base`).

| Step | Script |
|---|---|
| Data | `download_data.py`, `prepare_inputs.py` (see [`data/`](../data/README.md)) |
| Calibration | `calibrate_supply_curve.py`, `calibrate_battery_cycling.py`, `check_realism.py` |
| Tuning | `tune_estimators.py` |
| Simulation | `run_montecarlo.py`, `run_group_and_marginal.py` |
| Outputs | `summarise_results.py`, `plot_results.py`, `write_supplementary_tables.py` |
| All of the above | `run_all.py` |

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
`results/`. Statistics the calibration targets are marked. The paper's
Table A1 is built from this comparison.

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

## Monte Carlo study

```bash
uv run python scripts/run_montecarlo.py                 # scenario S0
uv run python scripts/run_montecarlo.py --scenario S3   # S0 to S6
uv run python scripts/run_montecarlo.py other.yaml --out results/
uv run python scripts/run_montecarlo.py --replications 10   # fewer
```

The scenarios are defined in `batsim/simulation/scenarios.py`. S0 is
the base, S1 to S5 each switch on one feature (thermal outages, price
shocks, thermal offers responding to residual demand, reserves, real
forecasts, a steeper supply curve), and S6 combines S1 to S4.

Each replication simulates 90 consecutive days starting on a random
date in the data period. Every simulated day is a historical day,
drawn from within 15 days of the same date in either year of the
data, with its demand, wind and solar availability and Victorian
price carried over together.

This writes three files to `results/`, named with the configuration
and the scenario (such as `base_S0`). They hold every replication's
true effect and estimates, a summary of each estimator's bias, error
and coverage, and the run's metadata (hashes of the configuration and
the hourly data, the seed, the package version, and the calibrated
market components, such as the thermal offer stack). For the
switchback benchmark, the column `carryover_bias` records how much of
its estimate comes from the batteries' operation carrying over between
blocks or anticipating the next block.

To rerun only some estimators, keeping the other estimators' rows:

```bash
uv run python scripts/run_montecarlo.py --scenario S2 \
    --estimators switchback
```

This replaces the switchback rows in
`results/base_S2_replications.csv.gz`, rewrites its summary, and adds
the update to its metadata.

## Group effects and fleet scaling

```bash
uv run python scripts/run_group_and_marginal.py --scenario S6 --workers 4
```

For one scenario (default S0), this computes each battery group's true
direct and total effects, and the true marginal effect and the two
proxies per 100 MW at fleet sizes from 0.25 to 2 times today's fleet.
It estimates them with bid-based re-clearing (E4) and the learned
supply stack (E3a) (see `batsim/evaluation/group_and_marginal.py`).
The paper uses S0 and S6. It writes, named with the configuration and
the scenario, the results of every replication and their summary, for
the group effects and for fleet scaling, and the run's metadata.

## Summaries

```bash
uv run python scripts/summarise_results.py
```

This rebuilds every summary from the per-replication files, so a
change to how results are summarised needs no new simulation. Besides
bias, RMSE and coverage, each summary gives the share of replications
whose estimate lies above and below the true effect, which shows
whether an estimator errs in one direction.

## Figures

```bash
uv run python scripts/plot_results.py
uv run python scripts/plot_results.py --bare --out results/figures/paper
```

This draws the schematic of how offers and bids set the price with
and without batteries (`batsim/reporting/schematic.py`) and the
study's six results figures (`batsim/reporting/figures.py`), and
writes them as PNG files to `results/figures/`. With `--bare`, the
figures have no headlines or footnotes, because the captions in the
paper carry them. The figures need the main study's summaries of all
scenarios (S0 to S6) and, for S6, its replications and the group and
fleet-scaling results. The headlines are written for the committed
results, so check them against any new run. Text is set in Times, to
match the paper: Times New Roman where installed, else the STIX font
that ships with matplotlib.

## Supplementary tables

```bash
uv run python scripts/write_supplementary_tables.py   # to results/tables/
```

This writes the tables of the Supplementary Material as CSV files, with
every number formatted as reported, and a text file with their
introductions, titles and notes (see `batsim/reporting/tables.py`). The
Supplementary Material typesets the same tables itself when it is
rendered, so this step is only needed for the tables as files.
