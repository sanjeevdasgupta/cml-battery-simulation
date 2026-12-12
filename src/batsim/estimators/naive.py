"""Naive regression (E1) of market quantities on net battery discharge.

The price and the wind and solar curtailment are each regressed on
the fleet's net discharge (discharging minus charging), controlling
for residual demand (demand minus available wind and solar) and the
hour of day:

    y_t = b * net_t + c * residual_demand_t + hour-of-day effects + e_t

The batteries' change in each hour is taken to be b * net_t. Removing
it from the observed price and curtailment gives the market without
batteries, on which every outcome is computed. This is how regression
studies of storage and renewables typically proceed. It is biased
because battery operation and prices are determined together, and
because a single slope cannot capture an effect that differs between
low-price and high-price hours.

Standard errors come from a moving-block bootstrap over whole days
(Künsch, 1989, Annals of Statistics 17(3), 1217-1241), refitting the
regressions on each resample, since most outcomes are ratios of the
regressions' predictions.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from batsim.estimators.base import (
    EstimateResult,
    bootstrap_std_errors,
    build_results,
)
from batsim.estimators.bootstrap import block_rows
from batsim.observe import AnalystData
from batsim.outcomes import outcome_effects
from batsim.types import FloatArray, IntArray

HOURS_PER_DAY = 24


@dataclasses.dataclass(frozen=True)
class NaiveSettings:
    """Bootstrap settings of the naive regression.

    Attributes
    ----------
    bootstrap_replications : int
        Number of bootstrap resamples for the standard error.
    bootstrap_block_days : int
        Length of the resampled blocks of days.
    seed : int
        Seed of the bootstrap.
    """

    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int


class NaiveRegression:
    """Ordinary least squares of price and curtailment on net discharge.

    Parameters
    ----------
    settings : NaiveSettings
        Bootstrap settings.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    """

    estimator_id = "naive_regression"

    def __init__(
        self, settings: NaiveSettings, confidence_level: float
    ) -> None:
        self.settings = settings
        self.confidence_level = confidence_level

    def estimate(self, data: AnalystData) -> list[EstimateResult]:
        """Estimate the fleet's effect on every outcome.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.

        Returns
        -------
        list of EstimateResult
            One estimate per outcome, with bootstrap standard error
            and normal confidence interval.
        """
        start = time.perf_counter()
        design = _design_matrix(data)
        components = np.column_stack(
            [
                data.price_aud_per_mwh,
                data.wind_available_mw - data.wind_dispatch_mw,
                data.solar_available_mw - data.solar_dispatch_mw,
            ]
        )
        net = data.fleet_net_discharge_mw

        def effects(rows: IntArray) -> dict[str, float]:
            slopes, *_ = np.linalg.lstsq(
                design[rows], components[rows], rcond=None
            )
            change = net[rows, np.newaxis] * slopes[0]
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
        return build_results(
            self.estimator_id,
            effects(np.arange(data.n_hours)),
            bootstrap_std_errors(replicates),
            self.confidence_level,
            time.perf_counter() - start,
        )


def _design_matrix(data: AnalystData) -> FloatArray:
    """Net discharge, residual demand and one dummy per hour of day.

    The hour-of-day dummies replace the constant. Net discharge is
    the first column.
    """
    residual_demand = (
        data.demand_mw - data.wind_available_mw - data.solar_available_mw
    )
    hour = data.timestamps.astype(np.int64) % HOURS_PER_DAY
    hour_dummies = (hour[:, np.newaxis] == np.arange(HOURS_PER_DAY)).astype(
        np.float64
    )
    design: FloatArray = np.column_stack(
        [data.fleet_net_discharge_mw, residual_demand, hour_dummies]
    )
    return design
