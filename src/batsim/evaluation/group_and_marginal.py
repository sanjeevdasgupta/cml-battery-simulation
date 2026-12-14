"""Effects beyond the whole fleet: battery groups and the marginal MW.

The main study targets the fleet's effect: every battery against
none. Because batteries interfere with one another, two further sets
of estimands follow, each computed from the simulation and estimated
by E4 (bid-based re-clearing, the best estimator with bid data) and
E3a (learned supply stack, the best with public data only).

Group effects, at today's fleet. Removing one group of batteries:

- with every other battery keeping its plan, gives the group's direct
  effect, which an analyst can target by removing that group's
  observed operation;
- with the other batteries re-planning, gives its total effect, which
  depends on behaviour never observed (Hudgens and Halloran, 2008,
  Journal of the American Statistical Association 103(482), 832-842).

Each estimate of the direct effect is compared with both, to show
what the data identify and how far that is from the total effect.

Fleet scaling. The fleet is scaled to fractions of today's size, with
batteries re-optimised at each size, giving per 100 MW of storage at
each size:

- the marginal effect: the change in each outcome from the next step
  up in fleet size, all batteries re-planning;
- the direct marginal effect: the change from scaling the current
  plan by the same step without re-planning, which an analyst can
  target by scaling the observed operation;
- the average effect: the fleet's short-run effect divided by its
  size.

Estimates of the direct marginal and average effects are compared
with their own truth and with the marginal effect. Butters, Dorsey and
Gowrisankaran (2025, Econometrica 93(3), 891-927) trace how storage's
price effects decline with capacity by simulation; here the declining
marginal effect is the truth an estimator would have to recover.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping

import pandas as pd

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.estimators.base import (
    FLEET_REMOVED,
    EstimateResult,
    OperationChangeEstimator,
    fleet_removed,
)
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.estimators.supply_stack import SupplyStack, SupplyStackSettings
from batsim.evaluation.montecarlo import true_effects
from batsim.evaluation.parallel import map_replications
from batsim.inputs.days import InputDays
from batsim.observe import market_path, observe
from batsim.outcomes import OUTCOMES, outcome_effects
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulation.counterfactuals import (
    short_run_counterfactual,
    with_fleet_scaled_fixed,
    without_battery_adapted,
    without_battery_fixed,
)
from batsim.simulation.run import SimResult, run_simulation

DIRECT = "direct"
"""Effect with every other battery keeping its plan."""
TOTAL = "total"
"""Effect with the other batteries re-planning."""

AVERAGE = "average"
"""Fleet's short-run effect per 100 MW of storage."""
DIRECT_MARGINAL = "direct_marginal"
"""Effect per 100 MW of scaling the current plan up by one step."""
MARGINAL = "marginal"
"""Effect per 100 MW of one more step of fleet size, re-planned."""

FLEET_STEP = 0.25
"""Step between fleet sizes, as a share of today's fleet."""
FLEET_FACTORS = tuple(FLEET_STEP * k for k in range(1, 9))
"""Fleet sizes simulated, as multiples of today's fleet: 0.25 to 2."""
PER_MW = 100.0
"""Effects are reported per this many MW of storage power."""
SCALED_UP = "scaled_up"
"""Name of the change scaling every battery's operation up."""

GROUP_SUMMARY_BY = ("battery", "outcome", "target", "estimator")
"""Columns the group effects are summarised by."""

SCALING_SUMMARY_BY = (
    "fleet_factor",
    "outcome",
    "quantity",
    "target",
    "estimator",
)
"""Columns the fleet-scaling results are summarised by."""

GROUP_COLUMNS = (
    "replication",
    "seed",
    "battery",
    "outcome",
    "target",
    "true_effect",
    "estimator",
    "estimate",
    "std_error",
    "ci_low",
    "ci_high",
    "runtime_s",
)
"""Columns of the group-effect results; ``target`` is ``direct`` or
``total``."""

SCALING_COLUMNS = (
    "replication",
    "seed",
    "fleet_factor",
    "fleet_mw",
    "outcome",
    "quantity",
    "target",
    "true_effect",
    "estimator",
    "estimate",
    "std_error",
    "ci_low",
    "ci_high",
    "runtime_s",
)
"""Columns of the fleet-scaling results. ``quantity`` is what is
estimated (``average`` or ``direct_marginal``), ``target`` what it is
compared with (the same quantity's truth, or ``marginal``)."""


def build_change_estimators(
    config: SimConfig,
) -> list[OperationChangeEstimator]:
    """Return E4 and E3a with settings from the configuration.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.

    Returns
    -------
    list of OperationChangeEstimator
        Bid-based re-clearing (E4) and the learned supply stack (E3a).
    """
    settings = config.estimators
    stack = SupplyStackSettings(**dataclasses.asdict(settings.supply_stack))
    return [
        BidBasedCounterfactual(),
        SupplyStack(stack, settings.confidence_level),
    ]


def scaled_market(market: CalibratedMarket, factor: float) -> CalibratedMarket:
    """Return the market with every battery's power and energy scaled.

    Parameters
    ----------
    market : CalibratedMarket
        Calibrated market components.
    factor : float
        Positive multiple of today's fleet.

    Returns
    -------
    CalibratedMarket
        The same market with a proportionally larger or smaller fleet.
    """
    if factor <= 0:
        raise ValueError("factor must be positive")
    return dataclasses.replace(
        market,
        batteries=tuple(
            dataclasses.replace(
                battery,
                power_mw=battery.power_mw * factor,
                energy_mwh=battery.energy_mwh * factor,
            )
            for battery in market.batteries
        ),
    )


def group_effects(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
    estimators: list[OperationChangeEstimator],
    factual: SimResult | None = None,
) -> pd.DataFrame:
    """Return each group's true direct and total effects and estimates.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    replication : int
        Replication index, starting at 0.
    estimators : list of OperationChangeEstimator
        Estimators of the direct effect.
    factual : SimResult, optional
        The replication's run with today's fleet, if already simulated.

    Returns
    -------
    pandas.DataFrame
        One row per battery, outcome, target and estimator, with the
        columns in ``GROUP_COLUMNS``.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    if factual is None:
        factual = run_simulation(
            config, market, days, SeedBundle.from_seed(seed)
        )
    names = factual.battery_plan.names
    truths = {
        battery: {
            DIRECT: true_effects(
                factual, without_battery_fixed(factual, config, battery)
            ),
            TOTAL: true_effects(
                factual,
                without_battery_adapted(config, market, days, seed, battery),
            ),
        }
        for battery in names
    }
    data = observe(factual, config)
    changes = {battery: {battery: 0.0} for battery in names}
    rows: list[dict[str, object]] = []
    for estimator in estimators:
        for battery, results in estimator.estimate_changes(
            data, changes
        ).items():
            for result in results:
                for target in (DIRECT, TOTAL):
                    rows.append(
                        {
                            "replication": replication,
                            "seed": seed,
                            "battery": battery,
                            "target": target,
                            "true_effect": truths[battery][target][
                                result.outcome
                            ],
                            **_estimate_columns(result),
                        }
                    )
    return pd.DataFrame(rows, columns=list(GROUP_COLUMNS))


def fleet_scaling(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
    estimators: list[OperationChangeEstimator],
    runs: Mapping[float, SimResult] | None = None,
) -> pd.DataFrame:
    """Return marginal, direct marginal and average effects by fleet size.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components with today's fleet.
    days : InputDays
        Historical days the inputs are drawn from.
    replication : int
        Replication index, starting at 0.
    estimators : list of OperationChangeEstimator
        Estimators of the direct marginal and average effects.
    runs : mapping of float to SimResult, optional
        The replication's runs at each size in ``FLEET_FACTORS``, if
        already simulated (see ``fleet_runs``).

    Returns
    -------
    pandas.DataFrame
        One row per fleet size below the largest, outcome, quantity,
        target and estimator, with the columns in ``SCALING_COLUMNS``.
        Effects are per 100 MW of storage power.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    if runs is None:
        runs = fleet_runs(config, market, days, replication)
    today_mw = sum(battery.power_mw for battery in market.batteries)
    step_mw = FLEET_STEP * today_mw
    rows: list[dict[str, object]] = []
    for factor, larger in zip(
        FLEET_FACTORS[:-1], FLEET_FACTORS[1:], strict=True
    ):
        factual = runs[factor]
        fleet_mw = factor * today_mw
        up = larger / factor
        truths = {
            MARGINAL: _per_mw(
                outcome_effects(
                    market_path(runs[larger]), market_path(factual)
                ),
                step_mw,
            ),
            DIRECT_MARGINAL: _per_mw(
                outcome_effects(
                    market_path(with_fleet_scaled_fixed(factual, config, up)),
                    market_path(factual),
                ),
                step_mw,
            ),
            AVERAGE: _per_mw(
                true_effects(
                    factual, short_run_counterfactual(factual, config)
                ),
                fleet_mw,
            ),
        }
        data = observe(factual, config)
        names = data.battery_names
        changes = {
            FLEET_REMOVED: fleet_removed(names),
            SCALED_UP: dict.fromkeys(names, up),
        }
        for estimator in estimators:
            estimates = estimator.estimate_changes(data, changes)
            quantities = {
                # Removing the fleet: observed minus without.
                AVERAGE: [
                    _rescaled(result, PER_MW / fleet_mw)
                    for result in estimates[FLEET_REMOVED]
                ],
                # Scaling up: observed minus scaled, so the sign flips.
                DIRECT_MARGINAL: [
                    _rescaled(result, -PER_MW / step_mw)
                    for result in estimates[SCALED_UP]
                ],
            }
            for quantity, results in quantities.items():
                for result in results:
                    for target in (quantity, MARGINAL):
                        rows.append(
                            {
                                "replication": replication,
                                "seed": seed,
                                "fleet_factor": factor,
                                "fleet_mw": fleet_mw,
                                "quantity": quantity,
                                "target": target,
                                "true_effect": truths[target][result.outcome],
                                **_estimate_columns(result),
                            }
                        )
    return pd.DataFrame(rows, columns=list(SCALING_COLUMNS))


def fleet_runs(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
) -> dict[float, SimResult]:
    """Simulate one replication at every size in ``FLEET_FACTORS``.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components with today's fleet.
    days : InputDays
        Historical days the inputs are drawn from.
    replication : int
        Replication index, starting at 0.

    Returns
    -------
    dict of float to SimResult
        The run at each fleet size, all with the replication's seed;
        the run at 1 is the replication's run with today's fleet.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    return {
        factor: run_simulation(
            config,
            scaled_market(market, factor),
            days,
            SeedBundle.from_seed(seed),
        )
        for factor in FLEET_FACTORS
    }


def replication_results(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    estimators: list[OperationChangeEstimator],
    replication: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one replication's group-effect and fleet-scaling results.

    Each fleet size is simulated once; the group effects use the run
    with today's fleet.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components with today's fleet.
    days : InputDays
        Historical days the inputs are drawn from.
    estimators : list of OperationChangeEstimator
        Estimators of the direct, direct marginal and average effects.
    replication : int
        Replication index, starting at 0.

    Returns
    -------
    group, scaling : pandas.DataFrame
        Results of ``group_effects`` and ``fleet_scaling``.
    """
    runs = fleet_runs(config, market, days, replication)
    return (
        group_effects(
            config, market, days, replication, estimators, runs[1.0]
        ),
        fleet_scaling(config, market, days, replication, estimators, runs),
    )


def run_group_and_marginal(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    n_replications: int | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the group-effect and fleet-scaling replications.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    n_replications : int, optional
        Number of replications; ``monte_carlo.n_replications`` by
        default. Replication ``r`` shares its seed with replication
        ``r`` of the main study.
    workers : int
        Number of processes the replications are spread over; the
        results do not depend on it.

    Returns
    -------
    group, scaling : pandas.DataFrame
        Results of ``group_effects`` and ``fleet_scaling`` for every
        replication.
    """
    n = (
        config.monte_carlo.n_replications
        if n_replications is None
        else n_replications
    )
    task = functools.partial(
        replication_results,
        config,
        market,
        days,
        build_change_estimators(config),
    )
    results = map_replications(task, n, workers)
    return (
        pd.concat([group for group, _ in results], ignore_index=True),
        pd.concat([scaling for _, scaling in results], ignore_index=True),
    )


def _per_mw(effects: Mapping[str, float], mw: float) -> dict[str, float]:
    """Express effects per ``PER_MW`` MW of storage power."""
    return {outcome: effects[outcome] * PER_MW / mw for outcome in OUTCOMES}


def _rescaled(result: EstimateResult, factor: float) -> EstimateResult:
    """Multiply an estimate and its interval by ``factor``."""
    bounds = sorted((result.ci_low * factor, result.ci_high * factor))
    return dataclasses.replace(
        result,
        estimate=result.estimate * factor,
        std_error=result.std_error * abs(factor),
        ci_low=bounds[0],
        ci_high=bounds[1],
    )


def _estimate_columns(result: EstimateResult) -> dict[str, object]:
    """Return the columns every result row shares."""
    return {
        "outcome": result.outcome,
        "estimator": result.estimator_id,
        "estimate": result.estimate,
        "std_error": result.std_error,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "runtime_s": result.runtime_s,
    }
