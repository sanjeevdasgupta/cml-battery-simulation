"""Naive regression of an outcome on the batteries' net discharge.

Each hourly outcome is regressed on the fleet's net discharge
(discharging minus charging), controlling for residual demand
(demand minus available wind and solar) and the hour of day:

    y_t = b * net_t + c * residual_demand_t + hour-of-day effects + e_t

The fleet's average effect is estimated as b times the average net
discharge. This is how regression studies of storage and renewables
typically proceed. It is biased because battery operation and prices
are determined together, and because a single slope cannot capture
an effect that differs between low-price and high-price hours.

Standard errors are heteroskedasticity- and autocorrelation-
consistent (Newey and West, 1987, Econometrica 55(3), 703-708).
"""

from __future__ import annotations

import time

import numpy as np
import numpy.typing as npt
import statsmodels.api as sm
from scipy import stats

from batsim.estimators.base import EstimateResult
from batsim.observe import AnalystData
from batsim.outcomes import hourly_outcome, outcome_hours
from batsim.types import FloatArray

HOURS_PER_DAY = 24


class NaiveRegression:
    """Ordinary least squares with Newey-West standard errors.

    Parameters
    ----------
    hac_max_lags : int
        Maximum lag of the Newey-West standard errors, hours.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    """

    estimator_id = "naive_regression"

    def __init__(self, hac_max_lags: int, confidence_level: float) -> None:
        self.hac_max_lags = hac_max_lags
        self.confidence_level = confidence_level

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
            Estimate, Newey-West standard error and confidence interval.
        """
        start = time.perf_counter()
        hours = outcome_hours(outcome, data.timestamps)
        y = hourly_outcome(
            outcome, data.price_aud_per_mwh, data.curtailment_mw
        )[hours]
        design = _design_matrix(data, data.fleet_net_discharge_mw, hours)
        net = data.fleet_net_discharge_mw[hours]
        fit = sm.OLS(y, design).fit(
            cov_type="HAC", cov_kwds={"maxlags": self.hac_max_lags}
        )
        slope = float(fit.params[0])
        slope_se = float(fit.bse[0])
        mean_net = float(net.mean())
        effect = slope * mean_net
        std_error = abs(mean_net) * slope_se
        z = float(stats.norm.ppf(0.5 + self.confidence_level / 2))
        return EstimateResult(
            estimator_id=self.estimator_id,
            outcome=outcome,
            estimate=effect,
            std_error=std_error,
            ci_low=effect - z * std_error,
            ci_high=effect + z * std_error,
            runtime_s=time.perf_counter() - start,
        )


def _design_matrix(
    data: AnalystData, net: FloatArray, hours: npt.NDArray[np.bool_]
) -> FloatArray:
    """Net discharge, residual demand and one dummy per hour of day.

    Only the rows of ``hours`` are kept. The hour-of-day dummies
    replace the constant; dummies of hours not present are dropped.
    Net discharge is the first column.
    """
    residual_demand = (
        data.demand_mw - data.wind_available_mw - data.solar_available_mw
    )[hours]
    net = net[hours]
    hour = data.timestamps[hours].astype(np.int64) % HOURS_PER_DAY
    hour_dummies = (hour[:, np.newaxis] == np.arange(HOURS_PER_DAY)).astype(
        np.float64
    )
    present = hour_dummies.any(axis=0)
    design: FloatArray = np.column_stack(
        [net, residual_demand, hour_dummies[:, present]]
    )
    return design
