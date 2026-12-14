"""Choice of the estimators' free settings on separate replications.

Some settings of the load-based machine learning (E2) and learned
supply stack (E3) estimators are not fixed by the methods they are
adapted from: for E2, the size of the gradient-boosted trees, the
spline's knots and the shortest supply regime; for E3, how many days
each day's thermal curve is fitted on, how many knots it has, and
whether the hourly supply shock is kept as a shift in price or in
capacity. They are chosen in the same way for both, by comparing
alternatives on replications whose seeds the Monte Carlo study does
not use, so that the choice never depends on the replications on which
the estimators are evaluated. Each replication is simulated once and
every alternative is applied to the same data. Alternatives are ranked
by their root mean squared error against the true short-run effect in
each scenario and outcome, among the alternatives of the same
estimator. Because the true effect is only known in simulation, the
chosen settings are a best case for each estimator.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any

import pandas as pd

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import short_run_counterfactual
from batsim.estimators.base import Estimator
from batsim.estimators.ml_counterfactual import (
    SPLINE,
    TREES,
    BoostingSettings,
    MLCounterfactual,
)
from batsim.estimators.supply_stack import SupplyStack, SupplyStackSettings
from batsim.evaluation.montecarlo import true_effects
from batsim.evaluation.parallel import map_replications
from batsim.inputs.days import InputDays
from batsim.observe import observe
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulate import run_simulation

TREES_ID = "ml_counterfactual"
SPLINE_ID = "spline_counterfactual"
STACK_ID = "supply_stack"
"""Identifiers of the tuned estimators: E2a, E2b and E3a (E3b shares
E3a's settings)."""

Setting = tuple[str, int | float | str]


@dataclasses.dataclass(frozen=True)
class Variant:
    """One combination of an estimator's settings.

    Attributes
    ----------
    estimator : str
        Identifier of the estimator: ``TREES_ID``, ``SPLINE_ID`` or
        ``STACK_ID``.
    settings : tuple of (str, value) pairs
        Settings that differ from the configuration, by the name of the
        configuration field.
    """

    estimator: str
    settings: tuple[Setting, ...]

    @property
    def name(self) -> str:
        """Label, such as ``"supply_stack: window_days=28, ..."``."""
        values = ", ".join(f"{key}={value}" for key, value in self.settings)
        return f"{self.estimator}: {values}"

    def build(self, config: SimConfig) -> Estimator:
        """Create the estimator with these settings.

        Parameters
        ----------
        config : SimConfig
            Configuration that supplies every other setting.

        Returns
        -------
        Estimator
            The estimator, with the least bootstrap the configuration
            allows, since only point estimates are compared.
        """
        changes: dict[str, Any] = dict(
            self.settings, bootstrap_replications=TUNING_BOOTSTRAP
        )
        level = config.estimators.confidence_level
        if self.estimator == STACK_ID:
            stack = dataclasses.replace(
                config.estimators.supply_stack, **changes
            )
            return SupplyStack(
                SupplyStackSettings(**dataclasses.asdict(stack)), level, None
            )
        boosting = dataclasses.replace(
            config.estimators.ml_counterfactual, **changes
        )
        return MLCounterfactual(
            BoostingSettings(**dataclasses.asdict(boosting)),
            level,
            control_function=False,
            model=TREES if self.estimator == TREES_ID else SPLINE,
        )


def _trees(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    num_leaves: int = 15,
    regime_min_days: int = 7,
) -> Variant:
    return Variant(
        TREES_ID,
        (
            ("n_estimators", n_estimators),
            ("learning_rate", learning_rate),
            ("num_leaves", num_leaves),
            ("regime_min_days", regime_min_days),
        ),
    )


def _spline(spline_knots: int, regime_min_days: int) -> Variant:
    return Variant(
        SPLINE_ID,
        (
            ("spline_knots", spline_knots),
            ("spline_regime_min_days", regime_min_days),
        ),
    )


def _stack(window_days: int, window_knots: int, shock: str) -> Variant:
    return Variant(
        STACK_ID,
        (
            ("window_days", window_days),
            ("window_knots", window_knots),
            ("shock", shock),
        ),
    )


VARIANTS: tuple[Variant, ...] = (
    _trees(),
    _trees(n_estimators=100, learning_rate=0.1),
    _trees(n_estimators=500),
    _trees(num_leaves=7),
    _trees(num_leaves=31),
    _trees(n_estimators=500, learning_rate=0.1, num_leaves=31),
    _trees(regime_min_days=14),
    *(_spline(knots, min_days) for knots in (4, 9) for min_days in (7, 14)),
    *(
        _stack(days, knots, "price")
        for days in (7, 14, 28)
        for knots in (4, 6, 9)
    ),
    _stack(7, 4, "capacity"),
    _stack(28, 9, "capacity"),
)
"""Alternatives compared. E2a: smaller, larger and more or less deeply
split trees than the configuration, and a longer shortest regime. E2b:
4 or 9 knots and a 7- or 14-day shortest regime. E3a: every window and
knot count with the price shock, and the capacity shock of Butters et
al. (2025) at the shortest and longest window."""

FIRST_REPLICATION = 1000
"""First replication index of the tuning runs; the study uses indices
from 0, so the tuning seeds are never among the evaluation seeds."""

TUNING_BOOTSTRAP = 2
"""Bootstrap resamples per estimate; only point estimates are compared,
so the least number the configuration allows is used."""


def tune_replication(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    replication: int,
    variants: Sequence[Variant] = VARIANTS,
) -> pd.DataFrame:
    """Estimate one replication's fleet effects with every variant.

    The replication is simulated once and every variant is applied to
    the same observed data.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration of one scenario.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    replication : int
        Replication index; tuning uses indices from
        ``FIRST_REPLICATION`` on.
    variants : sequence of Variant
        Settings to compare.

    Returns
    -------
    pandas.DataFrame
        One row per variant and outcome, with the columns
        ``replication``, ``seed``, ``estimator``, ``variant``,
        ``outcome``, ``true_effect`` and ``estimate``.
    """
    seed = replication_seed(config.monte_carlo.base_seed, replication)
    factual = run_simulation(config, market, days, SeedBundle.from_seed(seed))
    truth = true_effects(factual, short_run_counterfactual(factual, config))
    data = observe(factual, config)
    rows = [
        {
            "replication": replication,
            "seed": seed,
            "estimator": variant.estimator,
            "variant": variant.name,
            "outcome": result.outcome,
            "true_effect": truth[result.outcome],
            "estimate": result.estimate,
        }
        for variant in variants
        for result in variant.build(config).estimate(data)
    ]
    return pd.DataFrame(rows)


def _offset_replication(
    replication: int,
    first: int,
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    variants: Sequence[Variant],
) -> pd.DataFrame:
    return tune_replication(
        config, market, days, first + replication, variants
    )


def run_tuning(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    n_replications: int,
    workers: int = 1,
    first: int = FIRST_REPLICATION,
    variants: Sequence[Variant] = VARIANTS,
) -> pd.DataFrame:
    """Compare the variants on replications outside the study's.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration of one scenario.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    n_replications : int
        Number of tuning replications.
    workers : int, default 1
        Processes to spread the replications over.
    first : int, default FIRST_REPLICATION
        Index of the first tuning replication.
    variants : sequence of Variant
        Settings to compare.

    Returns
    -------
    pandas.DataFrame
        The rows of :func:`tune_replication` for every replication.
    """
    task = functools.partial(
        _offset_replication,
        first=first,
        config=config,
        market=market,
        days=days,
        variants=variants,
    )
    return pd.concat(
        map_replications(task, n_replications, workers), ignore_index=True
    )


def tuning_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Rank each estimator's variants by their error.

    Parameters
    ----------
    results : pandas.DataFrame
        Rows of :func:`run_tuning` with a ``scenario`` column added.

    Returns
    -------
    pandas.DataFrame
        One row per variant, with its root mean squared error and bias
        averaged over scenarios for each outcome (columns
        ``rmse_<outcome>`` and ``bias_<outcome>``) and its mean rank
        among the variants of the same estimator over every scenario
        and outcome (``mean_rank``, 1 is best), sorted by estimator and
        rank.
    """
    error = results["estimate"] - results["true_effect"]
    cells = (
        results.assign(error=error, squared=error**2)
        .groupby(["estimator", "scenario", "outcome", "variant"])
        .agg(bias=("error", "mean"), mse=("squared", "mean"))
    )
    cells["rmse"] = cells["mse"] ** 0.5
    cells["rank"] = cells.groupby(level=["estimator", "scenario", "outcome"])[
        "rmse"
    ].rank()
    wide = cells.reset_index().pivot_table(
        index=["estimator", "variant"],
        columns="outcome",
        values=["rmse", "bias"],
        aggfunc="mean",
    )
    names: list[str] = [
        "_".join(str(part) for part in column) for column in wide.columns
    ]
    wide.columns = pd.Index(names)
    wide["mean_rank"] = cells.groupby(level=["estimator", "variant"])[
        "rank"
    ].mean()
    return wide.reset_index().sort_values(["estimator", "mean_rank"])
