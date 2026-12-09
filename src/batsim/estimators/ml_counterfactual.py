"""Machine-learning counterfactual: learn the supply curve, remove load.

The price (or other outcome) is learned as a function of the load the
other generators must meet,

    Q_t = demand_t - available wind_t - available solar_t
          + battery charging_t - battery discharging_t,

and of controls X_t (hour of day, the neighbouring region's price and
the interconnector limits). The fleet's effect is the average
difference between the prediction at the observed load and at the
load without batteries, R_t (demand minus available wind and solar):

    effect = mean_t [ g(Q_t, X_t) - g(R_t, X_t) ].

Sánchez Canales et al. (2025) estimate supply curves from residual
load in the same way. Two models of g are available, each constrained
to move monotonically with load (rising for prices, falling for
curtailment and negative prices):

- trees: gradient-boosted trees (LightGBM; Ke et al., 2017, NeurIPS
  30), which predict a constant beyond the range of the data they
  learn from;
- spline: an additive model whose load term is piecewise linear, with
  knots at the deciles of observed load and every segment's slope
  constrained to the economic sign, continuing linearly beyond the
  outermost knots. Hour-of-day effects and the other controls enter
  linearly. Sánchez Canales et al. (2025) also use piecewise-linear
  supply curves. The model is fitted by bounded least squares.

Each model comes in two variants:

- naive: g is fitted directly. Battery load responds to prices and
  to supply shocks the analyst cannot see, so the fit is biased.
- control function (Petrin and Train, 2010, Journal of Marketing
  Research 47(1), 3-13): a first stage predicts Q_t from R_t and the
  controls; its residual, which carries the part of battery load not
  explained by weather and demand, enters g as an extra input and is
  held at its observed value in the prediction without batteries.

Following Abrell, Kosch and Rausch (2021), who check that the
counterfactual is "well covered by the observed distribution", each
estimate records the share of the outcome's hours whose load without
batteries lies outside the range of observed load. Trees predict a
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
from scipy import optimize, stats

from batsim.estimators.base import EstimateResult
from batsim.estimators.bootstrap import block_rows
from batsim.observe import AnalystData
from batsim.outcomes import (
    EVENING_PEAK_PRICE,
    MEAN_PRICE,
    hourly_outcome,
    outcome_hours,
)
from batsim.types import FloatArray, IntArray

HOURS_PER_DAY = 24
TREES = "trees"
SPLINE = "spline"

Predictor = Callable[[FloatArray], FloatArray]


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
        quantiles of observed load.
    """

    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int
    spline_knots: int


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

    def estimate(self, data: AnalystData, outcome: str) -> EstimateResult:
        """Estimate the fleet's average effect on ``outcome``.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.
        outcome : str
            Outcome identifier from ``batsim.outcomes``.

        Returns
        -------
        EstimateResult
            Estimate, bootstrap standard error, normal confidence
            interval and the share of hours that need extrapolation.
        """
        start = time.perf_counter()
        y = hourly_outcome(
            outcome, data.price_aud_per_mwh, data.curtailment_mw
        )
        hours = outcome_hours(outcome, data.timestamps)
        residual = (
            data.demand_mw - data.wind_available_mw - data.solar_available_mw
        )
        load = residual - data.fleet_net_discharge_mw
        controls = np.column_stack(
            [
                data.timestamps.astype(np.int64) % HOURS_PER_DAY,
                data.neighbour_price_aud_per_mwh,
                data.import_limit_mw,
                data.export_limit_mw,
            ]
        )
        sign = 1 if outcome in (MEAN_PRICE, EVENING_PEAK_PRICE) else -1
        all_rows = np.arange(data.n_hours)
        effect = self._effect(
            y, hours, load, residual, controls, sign, all_rows
        )
        rng = np.random.default_rng(self.settings.seed)
        resampled = np.array(
            [
                self._effect(
                    y,
                    hours,
                    load,
                    residual,
                    controls,
                    sign,
                    block_rows(
                        data.n_hours,
                        self.settings.bootstrap_block_days,
                        rng,
                    ),
                )
                for _ in range(self.settings.bootstrap_replications)
            ]
        )
        std_error = float(resampled.std(ddof=1))
        z = float(stats.norm.ppf(0.5 + self.confidence_level / 2))
        return EstimateResult(
            estimator_id=self.estimator_id,
            outcome=outcome,
            estimate=effect,
            std_error=std_error,
            ci_low=effect - z * std_error,
            ci_high=effect + z * std_error,
            runtime_s=time.perf_counter() - start,
            extrapolated_share=float(
                (
                    (residual[hours] < load.min())
                    | (residual[hours] > load.max())
                ).mean()
            ),
        )

    def _effect(
        self,
        y: FloatArray,
        hours: np.ndarray,
        load: FloatArray,
        residual: FloatArray,
        controls: FloatArray,
        sign: int,
        rows: IntArray,
    ) -> float:
        """Fit on ``rows`` and average the effect over its outcome hours."""
        factual = np.column_stack([load[rows], controls[rows]])
        without = np.column_stack([residual[rows], controls[rows]])
        constraints = [sign] + [0] * controls.shape[1]
        if self.control_function:
            first_stage = self._fit(
                without, load[rows], [0] * (controls.shape[1] + 1)
            )
            control = load[rows] - first_stage(without)
            factual = np.column_stack([factual, control])
            without = np.column_stack([without, control])
            constraints.append(0)
        predict = self._fit(factual, y[rows], constraints)
        selected = hours[rows]
        difference = predict(factual) - predict(without)
        return float(difference[selected].mean())

    def _fit(
        self, features: FloatArray, target: FloatArray, constraints: list[int]
    ) -> Predictor:
        """Fit the model; the first feature is load, the second the hour."""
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
            lgb.Dataset(features, label=target),
            num_boost_round=settings.n_estimators,
        )

        def predict(new: FloatArray) -> FloatArray:
            return np.asarray(booster.predict(new), dtype=np.float64)

        return predict


def _fit_spline(
    features: FloatArray, target: FloatArray, sign: int, n_knots: int
) -> Predictor:
    """Fit the monotone piecewise-linear additive model."""
    knots = np.unique(
        np.quantile(features[:, 0], np.linspace(0, 1, n_knots + 2)[1:-1])
    )
    design = _spline_design(features, knots)
    n_load = len(knots) + 1
    lower = np.full(design.shape[1], -np.inf)
    upper = np.full(design.shape[1], np.inf)
    if sign > 0:
        lower[-n_load:] = 0.0
    elif sign < 0:
        upper[-n_load:] = 0.0
    fit = optimize.lsq_linear(
        design, target, bounds=(lower, upper), method="bvls"
    )
    coefficients = fit.x

    def predict(new: FloatArray) -> FloatArray:
        values: FloatArray = _spline_design(new, knots) @ coefficients
        return values

    return predict


def _spline_design(features: FloatArray, knots: FloatArray) -> FloatArray:
    """Constant, hour dummies, linear controls and load segments.

    Each load column measures how far load runs through one segment
    between knots, so its coefficient is the slope in that segment;
    the first and last segments extend without limit.
    """
    load = features[:, 0]
    hour = features[:, 1].astype(np.int64)
    dummies = (hour[:, None] == np.arange(1, HOURS_PER_DAY)).astype(float)
    segments = [np.minimum(load - knots[0], 0.0)]
    segments += [
        np.clip(load - start, 0.0, stop - start)
        for start, stop in zip(knots[:-1], knots[1:], strict=True)
    ]
    segments.append(np.maximum(load - knots[-1], 0.0))
    design: FloatArray = np.column_stack(
        [np.ones(len(load)), dummies, features[:, 2:], *segments]
    )
    return design
