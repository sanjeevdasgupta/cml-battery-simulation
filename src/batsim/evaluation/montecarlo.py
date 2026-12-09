"""Run replications and compare each estimator with the true effect.

Each replication draws its own period of historical days, simulates
the market with the battery fleet, computes the true short-run and
long-run effects from the matching counterfactual runs, and applies
every estimator to the observable data only: the factual run's, or,
for the switchback benchmark, a switchback run's. All runs share the
replication's inputs and random numbers.
Each estimate is compared with both true effects.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

import pandas as pd

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import (
    long_run_counterfactual,
    short_run_counterfactual,
    without_battery_adapted,
    without_battery_fixed,
)
from batsim.estimators.base import Estimator
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.estimators.ml_counterfactual import (
    SPLINE,
    BoostingSettings,
    MLCounterfactual,
)
from batsim.estimators.naive import NaiveRegression
from batsim.estimators.supply_stack import (
    COMMIT,
    SupplyStack,
    SupplyStackSettings,
)
from batsim.estimators.switchback import SwitchbackEstimator
from batsim.inputs.days import InputDays
from batsim.observe import observe
from batsim.outcomes import OUTCOMES, hourly_outcome, outcome_hours
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulate import SimResult, run_simulation
from batsim.switchback import run_switchback

logger = logging.getLogger(__name__)

SHORT_RUN = "short_run"
"""True effect with every other participant's offers held fixed."""
LONG_RUN = "long_run"
"""True effect with thermal offers responding to the batteries."""

RESULT_COLUMNS = (
    "replication",
    "seed",
    "outcome",
    "horizon",
    "true_effect",
    "estimator",
    "estimate",
    "std_error",
    "ci_low",
    "ci_high",
    "runtime_s",
    "extrapolated_share",
)


def build_estimators(config: SimConfig) -> list[Estimator]:
    """Create every estimator with its settings from the configuration.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.

    Returns
    -------
    list of Estimator
        Naive regression, machine-learning counterfactuals with trees
        and with a spline (each naive and with a control function),
        learned supply stack (also shifted with committed capacity),
        bid-based counterfactual and the switchback benchmark.
    """
    settings = config.estimators
    stack = SupplyStackSettings(**dataclasses.asdict(settings.supply_stack))
    boosting = BoostingSettings(
        **dataclasses.asdict(settings.ml_counterfactual)
    )
    return [
        NaiveRegression(
            settings.naive_regression.hac_max_lags,
            settings.confidence_level,
        ),
        MLCounterfactual(
            boosting, settings.confidence_level, control_function=False
        ),
        MLCounterfactual(
            boosting, settings.confidence_level, control_function=True
        ),
        MLCounterfactual(
            boosting,
            settings.confidence_level,
            control_function=False,
            model=SPLINE,
        ),
        MLCounterfactual(
            boosting,
            settings.confidence_level,
            control_function=True,
            model=SPLINE,
        ),
        *(
            SupplyStack(stack, settings.confidence_level, shifter)
            for shifter in (None, COMMIT)
        ),
        BidBasedCounterfactual(),
        SwitchbackEstimator(
            settings.switchback.block_hours,
            settings.switchback.burn_in_hours,
            settings.confidence_level,
        ),
    ]


def true_effect(
    factual: SimResult, counterfactual: SimResult, outcome: str
) -> float:
    """Return the fleet's average effect on an outcome over the period.

    Parameters
    ----------
    factual, counterfactual : SimResult
        Runs with and without the batteries.
    outcome : str
        Outcome identifier from ``batsim.outcomes``.

    Returns
    -------
    float
        Average over the outcome's hours of the factual minus the
        counterfactual outcome.
    """
    with_batteries = hourly_outcome(
        outcome, factual.price_aud_per_mwh, factual.curtailment_mw
    )
    without = hourly_outcome(
        outcome,
        counterfactual.price_aud_per_mwh,
        counterfactual.curtailment_mw,
    )
    hours = outcome_hours(outcome, factual.inputs.timestamps)
    return float((with_batteries - without)[hours].mean())


def run_replication(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
    estimators: Sequence[Estimator],
) -> pd.DataFrame:
    """Simulate one replication and apply every estimator.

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
    estimators : sequence of Estimator
        Estimators to apply.

    Returns
    -------
    pandas.DataFrame
        One row per outcome and estimator, with the columns in
        ``RESULT_COLUMNS``.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    factual = run_simulation(config, market, days, SeedBundle.from_seed(seed))
    counterfactuals = {
        SHORT_RUN: short_run_counterfactual(factual, config),
        LONG_RUN: long_run_counterfactual(factual, config, market),
    }
    data = observe(factual, config)
    switchback_data = (
        observe(run_switchback(config, market, days, seed), config)
        if any(_uses_switchback(estimator) for estimator in estimators)
        else None
    )
    rows: list[dict[str, object]] = []
    for outcome in OUTCOMES:
        truths = {
            horizon: true_effect(factual, counterfactual, outcome)
            for horizon, counterfactual in counterfactuals.items()
        }
        for estimator in estimators:
            observed = (
                switchback_data
                if switchback_data is not None and _uses_switchback(estimator)
                else data
            )
            result = estimator.estimate(observed, outcome)
            rows.extend(
                {
                    "replication": replication,
                    "seed": seed,
                    "outcome": outcome,
                    "horizon": horizon,
                    "true_effect": truth,
                    "estimator": result.estimator_id,
                    "estimate": result.estimate,
                    "std_error": result.std_error,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                    "runtime_s": result.runtime_s,
                    "extrapolated_share": result.extrapolated_share,
                }
                for horizon, truth in truths.items()
            )
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def _uses_switchback(estimator: Estimator) -> bool:
    """Whether an estimator works on the switchback run's data."""
    return bool(getattr(estimator, "uses_switchback_run", False))


def run_monte_carlo(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> pd.DataFrame:
    """Run all configured replications.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; ``monte_carlo.n_replications`` sets
        the number of replications.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.

    Returns
    -------
    pandas.DataFrame
        One row per replication, outcome and estimator.
    """
    estimators = build_estimators(config)
    n_replications = config.monte_carlo.n_replications
    frames = []
    for replication in range(n_replications):
        logger.info("replication %d of %d", replication + 1, n_replications)
        frames.append(
            run_replication(config, market, days, replication, estimators)
        )
    return pd.concat(frames, ignore_index=True)


BATTERY_EFFECT_COLUMNS = (
    "replication",
    "seed",
    "outcome",
    "battery",
    "direct_effect",
    "total_effect",
    "spillover",
    "fleet_short_run_effect",
)


def battery_effects(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
) -> pd.DataFrame:
    """Return each battery's true direct, total and spillover effects.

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

    Returns
    -------
    pandas.DataFrame
        One row per outcome and battery, with the columns in
        ``BATTERY_EFFECT_COLUMNS``. ``fleet_short_run_effect`` repeats
        the whole fleet's short-run effect, for comparison with the
        sum of the direct effects.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    factual = run_simulation(config, market, days, SeedBundle.from_seed(seed))
    fleet = short_run_counterfactual(factual, config)
    rows = []
    for battery in factual.battery_plan.names:
        fixed = without_battery_fixed(factual, config, battery)
        adapted = without_battery_adapted(config, market, days, seed, battery)
        for outcome in OUTCOMES:
            direct = true_effect(factual, fixed, outcome)
            total = true_effect(factual, adapted, outcome)
            rows.append(
                {
                    "replication": replication,
                    "seed": seed,
                    "outcome": outcome,
                    "battery": battery,
                    "direct_effect": direct,
                    "total_effect": total,
                    "spillover": total - direct,
                    "fleet_short_run_effect": true_effect(
                        factual, fleet, outcome
                    ),
                }
            )
    return pd.DataFrame(rows, columns=list(BATTERY_EFFECT_COLUMNS))


def run_battery_effects(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> pd.DataFrame:
    """Return the per-battery effects of all configured replications.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.

    Returns
    -------
    pandas.DataFrame
        One row per replication, outcome and battery.
    """
    return pd.concat(
        [
            battery_effects(config, market, days, replication)
            for replication in range(config.monte_carlo.n_replications)
        ],
        ignore_index=True,
    )
