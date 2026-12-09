"""Run replications and compare each estimator with the true effect.

Each replication draws its own period of historical days, simulates
the market with the battery fleet, computes the true short-run and
long-run effects from the matching counterfactual runs, and applies
every estimator to the observable data only. The factual and
counterfactual runs share the replication's inputs and random numbers.
Each estimate is compared with both true effects.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pandas as pd

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import (
    long_run_counterfactual,
    short_run_counterfactual,
)
from batsim.estimators.base import Estimator
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.estimators.naive import NaiveRegression
from batsim.inputs.days import InputDays
from batsim.observe import observe
from batsim.outcomes import OUTCOMES, hourly_outcome, outcome_hours
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulate import SimResult, run_simulation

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
        Naive regression and bid-based counterfactual.
    """
    settings = config.estimators
    return [
        NaiveRegression(
            settings.naive_regression.hac_max_lags,
            settings.confidence_level,
        ),
        BidBasedCounterfactual(),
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
    rows: list[dict[str, object]] = []
    for outcome in OUTCOMES:
        truths = {
            horizon: true_effect(factual, counterfactual, outcome)
            for horizon, counterfactual in counterfactuals.items()
        }
        for estimator in estimators:
            result = estimator.estimate(data, outcome)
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
                }
                for horizon, truth in truths.items()
            )
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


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
