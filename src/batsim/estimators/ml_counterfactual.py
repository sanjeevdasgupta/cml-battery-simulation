"""Load-based machine-learning counterfactual (E2a trees, E2b spline).

The price and the wind and solar curtailment are each learned as a
function of the load the other generators must meet,

    Q_t = demand_t - available wind_t - available solar_t
          + battery charging_t - battery discharging_t,

and of controls X_t (hour of day, the neighbouring region's price and
the interconnector limits), within supply regimes. The batteries'
change in each hour is the
difference between the prediction at the observed load and at the
load without batteries, R_t (demand minus available wind and solar):

    change_t = g(Q_t, X_t) - g(R_t, X_t).

Removing these changes from the observed price and curtailment gives
the market without batteries, on which every outcome is computed.

Sánchez Canales et al. (2025, arXiv:2511.23068) estimate the price as a
monotone piecewise-linear function of residual load, one curve per
supply regime, and find the regimes by segmenting the time series (see
:mod:`batsim.estimators.regimes`); this estimator does the same. It
departs from the paper in three ways that should improve it: load is
measured with available rather than dispatched wind and solar, because
South Australian wind and solar offer at negative prices and are
curtailed by price, so dispatched output is itself an outcome of the
battery's effect; the load curve has more breakpoints, so it can follow
both the price floor and the scarcity end of the curve; and observed
supply shifters (hour of day, neighbouring price, interconnector
limits) enter as controls, shared across regimes. Two models of g are
available, each constrained
to move monotonically with load (rising for prices, falling for
curtailment and negative prices):

- trees (E2a): gradient-boosted trees (LightGBM; Ke et al., 2017,
  NeurIPS 30), which predict a constant beyond the range of the data
  they learn from;
- spline (E2b): an additive model whose load term is piecewise linear
  in each regime, with knots at the deciles of the regime's observed
  load and every segment's slope constrained to the economic sign,
  continuing linearly beyond the outermost knots. Each regime has its
  own level; hour-of-day effects and the other controls enter
  linearly. The model is fitted by bounded least squares.

The trees take the regime as a categorical input.

Each model is fitted directly, as in the literature. Battery load
responds to prices and to supply shocks the analyst cannot see, so
the fit is biased. A control-function variant is available as a
robustness check (Petrin and Train, 2010, Journal of Marketing
Research 47(1), 3-13; not part of the default set): a first stage
predicts Q_t from R_t and the controls; its residual, which carries
the part of battery load not explained by weather and demand, enters
g as an extra input and is held at its observed value in the
prediction without batteries.

Following Abrell, Kosch and Rausch (2021), who check that the
counterfactual is "well covered by the observed distribution", each
estimate records the share of the outcome's hours whose load without
batteries lies outside the range of observed load in their regime.
Trees predict a
constant beyond that range, so effects there are understated.

Standard errors come from a moving-block bootstrap over whole days
(Künsch, 1989, Annals of Statistics 17(3), 1217-1241), refitting the
model on each resample.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable

import lightgbm as lgb
import numpy as np

from batsim.estimators.base import (
    EstimateResult,
    bootstrap_std_errors,
    build_results,
)
from batsim.estimators.bootstrap import block_rows
from batsim.estimators.fitting import (
    bounded_least_squares,
    segment_columns,
    spline_knots,
)
from batsim.estimators.regimes import supply_regimes
from batsim.observe import AnalystData
from batsim.outcomes import OUTCOMES, outcome_effects, outcome_hours
from batsim.types import BoolArray, FloatArray, IntArray

HOURS_PER_DAY = 24
TREES = "trees"
SPLINE = "spline"

Predictor = Callable[[FloatArray], FloatArray]

REGIME_COLUMN = 5
"""Column of the regime among the features: after load, the hour and
three linear controls."""

COMPONENT_SIGNS = (1, -1, -1)
"""Direction in which price, wind curtailment and solar curtailment
move with load."""


@dataclasses.dataclass(frozen=True)
class BoostingSettings:
    """Settings of the gradient-boosted trees and the bootstrap.

    Attributes
    ----------
    n_estimators : int
        Number of trees.
    learning_rate : float
        Shrinkage applied to each tree.
    num_leaves : int
        Most leaves per tree.
    min_child_samples : int
        Fewest hours in a leaf.
    bootstrap_replications : int
        Number of bootstrap resamples for the standard error.
    bootstrap_block_days : int
        Length of the resampled blocks of days.
    seed : int
        Seed of the trees and the bootstrap.
    spline_knots : int
        Number of interior knots of the spline's load term, placed at
        quantiles of each regime's observed load.
    regime_min_days : int
        Fewest days in a supply regime of the trees (E2a).
    spline_regime_min_days : int
        Fewest days in a supply regime of the spline (E2b).
    """

    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int
    spline_knots: int
    regime_min_days: int
    spline_regime_min_days: int


class MLCounterfactual:
    """Learned supply curve with battery load removed.

    Parameters
    ----------
    settings : BoostingSettings
        Model and bootstrap settings.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    control_function : bool
        Whether to add the first-stage residual as a control function.
    model : str
        ``"trees"`` (gradient-boosted trees) or ``"spline"``
        (monotone piecewise-linear additive model).
    """

    def __init__(
        self,
        settings: BoostingSettings,
        confidence_level: float,
        control_function: bool,
        model: str = TREES,
    ) -> None:
        if model not in (TREES, SPLINE):
            raise ValueError(f"unknown model {model!r}")
        self.settings = settings
        self.confidence_level = confidence_level
        self.control_function = control_function
        self.model = model
        prefix = "ml" if model == TREES else "spline"
        suffix = "control_function" if control_function else "counterfactual"
        self.estimator_id = f"{prefix}_{suffix}"

    def estimate(self, data: AnalystData) -> list[EstimateResult]:
        """Estimate the fleet's effect on every outcome.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.

        Returns
        -------
        list of EstimateResult
            One estimate per outcome, with bootstrap standard error,
            normal confidence interval and the share of the outcome's
            hours that need extrapolation.
        """
        start = time.perf_counter()
        residual = (
            data.demand_mw - data.wind_available_mw - data.solar_available_mw
        )
        load = residual - data.fleet_net_discharge_mw
        hours = data.timestamps.astype(np.int64)
        regime = supply_regimes(
            data.price_aud_per_mwh,
            load,
            hours // HOURS_PER_DAY,
            self.settings.spline_regime_min_days
            if self.model == SPLINE
            else self.settings.regime_min_days,
        )
        # The regime is the last control; the model treats it as a
        # category, not a number.
        controls = np.column_stack(
            [
                hours % HOURS_PER_DAY,
                data.neighbour_price_aud_per_mwh,
                data.import_limit_mw,
                data.export_limit_mw,
                regime,
            ]
        )
        components = np.column_stack(
            [
                data.price_aud_per_mwh,
                data.wind_available_mw - data.wind_dispatch_mw,
                data.solar_available_mw - data.solar_dispatch_mw,
            ]
        )

        def effects(rows: IntArray) -> dict[str, float]:
            change = self._changes(components, load, residual, controls, rows)
            observed = data.path.take(rows)
            return outcome_effects(
                observed,
                observed.without_battery_changes(
                    change[:, 0], change[:, 1], change[:, 2]
                ),
            )

        rng = np.random.default_rng(self.settings.seed)
        replicates = [
            effects(
                block_rows(
                    data.n_hours, self.settings.bootstrap_block_days, rng
                )
            )
            for _ in range(self.settings.bootstrap_replications)
        ]
        low = np.array([load[regime == r].min() for r in regime])
        high = np.array([load[regime == r].max() for r in regime])
        outside = (residual < low) | (residual > high)
        return build_results(
            self.estimator_id,
            effects(np.arange(data.n_hours)),
            bootstrap_std_errors(replicates),
            self.confidence_level,
            time.perf_counter() - start,
            extrapolated_share={
                outcome: float(
                    outside[outcome_hours(outcome, data.timestamps)].mean()
                )
                for outcome in OUTCOMES
            },
        )

    def _changes(
        self,
        components: FloatArray,
        load: FloatArray,
        residual: FloatArray,
        controls: FloatArray,
        rows: IntArray,
    ) -> FloatArray:
        """Fit on ``rows`` and return each component's change there.

        Price rises with load; curtailment falls with it.
        """
        factual = np.column_stack([load[rows], controls[rows]])
        without = np.column_stack([residual[rows], controls[rows]])
        extra: list[int] = []
        if self.control_function:
            first_stage = self._fit(
                without, load[rows], [0] * (controls.shape[1] + 1)
            )
            control = load[rows] - first_stage(without)
            factual = np.column_stack([factual, control])
            without = np.column_stack([without, control])
            extra = [0]
        changes = []
        for column, sign in enumerate(COMPONENT_SIGNS):
            constraints = [sign] + [0] * controls.shape[1] + extra
            predict = self._fit(factual, components[rows, column], constraints)
            changes.append(predict(factual) - predict(without))
        change: FloatArray = np.column_stack(changes)
        return change

    def _fit(
        self, features: FloatArray, target: FloatArray, constraints: list[int]
    ) -> Predictor:
        """Fit the model.

        Features are load, the hour, the linear controls, the regime
        and, with a control function, the first-stage residual.
        """
        if self.model == SPLINE:
            return _fit_spline(
                features, target, constraints[0], self.settings.spline_knots
            )
        return self._fit_trees(features, target, constraints)

    def _fit_trees(
        self, features: FloatArray, target: FloatArray, constraints: list[int]
    ) -> Predictor:
        """Fit gradient-boosted trees with monotone constraints."""
        settings = self.settings
        params = {
            "objective": "regression",
            "learning_rate": settings.learning_rate,
            "num_leaves": settings.num_leaves,
            "min_data_in_leaf": settings.min_child_samples,
            "monotone_constraints": constraints,
            "seed": settings.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "verbose": -1,
        }
        booster = lgb.train(
            params,
            lgb.Dataset(
                features,
                label=target,
                categorical_feature=[REGIME_COLUMN],
            ),
            num_boost_round=settings.n_estimators,
        )

        def predict(new: FloatArray) -> FloatArray:
            return np.asarray(booster.predict(new), dtype=np.float64)

        return predict


def _fit_spline(
    features: FloatArray, target: FloatArray, sign: int, n_knots: int
) -> Predictor:
    """Fit the monotone piecewise-linear additive model."""
    regime = features[:, REGIME_COLUMN].astype(np.int64)
    knots = {
        r: spline_knots(features[regime == r, 0], n_knots)
        for r in np.unique(regime)
    }
    design, is_load = _spline_design(features, knots)
    lower = np.full(design.shape[1], -np.inf)
    upper = np.full(design.shape[1], np.inf)
    if sign > 0:
        lower[is_load] = 0.0
    elif sign < 0:
        upper[is_load] = 0.0
    coefficients = bounded_least_squares(design, target, lower, upper)

    def predict(new: FloatArray) -> FloatArray:
        values: FloatArray = _spline_design(new, knots)[0] @ coefficients
        return values

    return predict


def _spline_design(
    features: FloatArray, knots: dict[int, FloatArray]
) -> tuple[FloatArray, BoolArray]:
    """Regime levels, hour dummies, linear controls and load segments.

    Each regime has its own level and its own load segments. Each load
    column measures how far load runs through one segment between that
    regime's knots, so its coefficient is the slope in that segment;
    the first and last segments extend without limit.

    Returns
    -------
    design : numpy.ndarray of float
        One row per hour.
    is_load : numpy.ndarray of bool
        Which columns are load segments.
    """
    load = features[:, 0]
    hour = features[:, 1].astype(np.int64)
    regime = features[:, REGIME_COLUMN].astype(np.int64)
    dummies = (hour[:, None] == np.arange(1, HOURS_PER_DAY)).astype(float)
    linear = np.delete(features, [0, 1, REGIME_COLUMN], axis=1)
    levels = np.column_stack([regime == r for r in knots]).astype(float)
    segments = [
        segment_columns(load, regime_knots) * (regime == r)[:, None]
        for r, regime_knots in knots.items()
    ]
    design: FloatArray = np.column_stack([levels, dummies, linear, *segments])
    n_load = sum(part.shape[1] for part in segments)
    is_load: BoolArray = np.arange(design.shape[1]) >= design.shape[1] - n_load
    return design, is_load
