"""Learned supply stack (E3a, E3b): re-clear from learned supply.

Rather than learning the price from total load, the supply of each
group of participants is learned from public market outcomes, and the
market is cleared again with battery load removed. This follows
Butters, Dorsey and Gowrisankaran (2025, Econometrica 93(3), 891-927),
who estimate "a supply relationship for dispatchable generators" with
day-specific parameters that capture "generator outages, transmission
congestion, and changes in fuel prices", assumed "invariant to
installed battery capacity".

Three supply relations are learned, each monotone:

- the price as a function of thermal output, plus a shift for each
  day, as in Butters et al. Each hour's residual (the observed price
  minus the fitted one) is kept when clearing without batteries, so
  hourly supply shocks carry over to the counterfactual, as Butters et
  al. keep their supply unobservable. Inverting the curve gives the
  thermal output offered at any price in that hour;
- the shares of available wind and of available solar output
  dispatched, each as a function of price (curtailment);
- net imports as a function of the gap between the region's price and
  the neighbour's, learned from hours in which the interconnector is
  not at a limit and capped at the published limits.

Each is a piecewise-linear spline with knots at quantiles of its
input and every segment's slope constrained to be non-negative,
fitted by bounded least squares. In every hour, the price is the one
at which the three together supply demand net of battery operation,
found by bisection between the price floor and cap. The fleet's effect
on each outcome is its value on the market cleared with the observed
battery operation minus its value on the market cleared without it.
Clearing with only some batteries removed, or their output scaled,
estimates the direct effect of a group or of a proportional change in
the fleet's operation, from the same learned stack.

Thermal offers also move with commitment: firms that commit more units
offer more capacity, which moves the curve sideways, so a single
learned curve mixes moves along it with shifts of it. Butters et al.
write the price in terms of spare capacity, capacity minus dispatchable
output. The plain variant (E3a) leaves this out; the commit variant
(E3b) lets the price depend on
thermal output minus a multiple of committed thermal capacity, each
measured from its average; the multiple is estimated between 0 and 2
(1 is Butters et al.'s spare-capacity form). Committed capacity is the
registered capacity of thermal units generating, which can be built
from published unit output (AEMO dispatch, ENTSO-E generation per unit,
EPA hourly emissions data). Commitment without batteries is not
observed, so it is held as observed and the estimate targets the
short-run effect.

Standard errors come from a moving-block bootstrap over whole days.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping

import numpy as np
from scipy import optimize

from batsim.estimators.base import (
    FLEET_REMOVED,
    EstimateResult,
    OperationChange,
    bootstrap_std_errors,
    build_results,
    fleet_removed,
)
from batsim.estimators.bootstrap import block_rows
from batsim.estimators.fitting import (
    bounded_least_squares,
    segment_columns,
    spline_knots,
)
from batsim.observe import AnalystData
from batsim.outcomes import MarketPath, outcome_effects
from batsim.types import FloatArray, IntArray

HOURS_PER_DAY = 24
COMMIT = "commit"
LIMIT_TOLERANCE_MW = 5.0
"""Flow within this distance of a limit counts as at the limit, MW."""
MIN_AVAILABLE_MW = 1.0
"""Hours with less wind (or solar) available are left out of the
curtailment fit for wind (or solar), MW."""
BISECTION_STEPS = 60
MAX_CAPACITY_RESPONSE = 2.0
"""Largest multiple of committed capacity the curve may shift by."""
CAPACITY_RESPONSE_TOLERANCE = 0.01
THERMAL_GRID_POINTS = 4001
THERMAL_GRID_REACH = 2.0
"""The learned thermal curve is inverted on a grid reaching this many
times the observed range above the highest observation (and once that
range below the lowest); it extends linearly beyond the data."""


@dataclasses.dataclass(frozen=True)
class SupplyStackSettings:
    """Settings of the learned supply stack.

    Attributes
    ----------
    knots : int
        Number of interior knots of each supply spline.
    bootstrap_replications : int
        Number of bootstrap resamples for the standard error.
    bootstrap_block_days : int
        Length of the resampled blocks of days.
    seed : int
        Seed of the bootstrap.
    """

    knots: int
    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int


@dataclasses.dataclass(frozen=True)
class _Stack:
    """Learned supply of thermal, wind and solar, and imports."""

    thermal: Callable[[FloatArray], FloatArray]
    wind_share: Callable[[FloatArray], FloatArray]
    solar_share: Callable[[FloatArray], FloatArray]
    net_imports: Callable[[FloatArray], FloatArray]


class SupplyStack:
    """Market re-cleared from learned supply relations.

    Parameters
    ----------
    settings : SupplyStackSettings
        Spline and bootstrap settings.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    shifter : str, optional
        ``"commit"`` to shift the thermal curve with committed
        capacity (E3b); none by default (E3a).
    """

    def __init__(
        self,
        settings: SupplyStackSettings,
        confidence_level: float,
        shifter: str | None = None,
    ) -> None:
        if shifter not in (None, COMMIT):
            raise ValueError(f"unknown shifter {shifter!r}")
        self.settings = settings
        self.confidence_level = confidence_level
        self.shifter = shifter
        self.estimator_id = (
            "supply_stack" if shifter is None else f"supply_stack_{shifter}"
        )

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
        change = fleet_removed(data.battery_names)
        return self.estimate_changes(data, {FLEET_REMOVED: change})[
            FLEET_REMOVED
        ]

    def estimate_changes(
        self, data: AnalystData, changes: Mapping[str, OperationChange]
    ) -> dict[str, list[EstimateResult]]:
        """Estimate the effect of changing the batteries' operation.

        The stack is learned once per resample, and every change is
        cleared on it.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.
        changes : mapping of str to OperationChange
            Named changes: a factor for the operation of each battery.

        Returns
        -------
        dict of str to list of EstimateResult
            For each change, one estimate per outcome of the outcome
            with the observed operation minus with the changed one,
            with bootstrap standard error and normal confidence
            interval.
        """
        start = time.perf_counter()
        rng = np.random.default_rng(self.settings.seed)
        replicates = [
            self._effects(
                data,
                block_rows(
                    data.n_hours, self.settings.bootstrap_block_days, rng
                ),
                changes,
            )
            for _ in range(self.settings.bootstrap_replications)
        ]
        effects = self._effects(data, np.arange(data.n_hours), changes)
        runtime = time.perf_counter() - start
        return {
            name: build_results(
                self.estimator_id,
                effects[name],
                bootstrap_std_errors([r[name] for r in replicates]),
                self.confidence_level,
                runtime,
            )
            for name in changes
        }

    def _effects(
        self,
        data: AnalystData,
        rows: IntArray,
        changes: Mapping[str, OperationChange],
    ) -> dict[str, dict[str, float]]:
        """Learn the stack on ``rows`` and return each change's effects."""
        stack = self._learn(data, rows)
        observed = data.path.take(rows)
        wind = observed.wind_available_mw
        solar = observed.solar_available_mw
        battery = (data.battery_discharge_mw - data.battery_charge_mw)[rows]
        demand = data.demand_mw[rows]
        neighbour = data.neighbour_price_aud_per_mwh[rows]
        import_limit = data.import_limit_mw[rows]
        export_limit = data.export_limit_mw[rows]
        caps = data.price_cap_aud_per_mwh[rows]
        floor = data.price_floor_aud_per_mwh

        def supply(price: FloatArray) -> FloatArray:
            imports = np.clip(
                stack.net_imports(price - neighbour),
                -export_limit,
                import_limit,
            )
            offered: FloatArray = (
                stack.thermal(price)
                + wind * stack.wind_share(price)
                + solar * stack.solar_share(price)
                + imports
            )
            return offered

        def cleared(factors: FloatArray) -> MarketPath:
            """Market cleared with each battery's output scaled."""
            price = _clearing_price(
                supply, demand - battery @ factors, floor, caps
            )
            return dataclasses.replace(
                observed,
                price_aud_per_mwh=price,
                wind_dispatch_mw=wind * stack.wind_share(price),
                solar_dispatch_mw=solar * stack.solar_share(price),
            )

        with_observed = cleared(np.ones(len(data.battery_names)))
        return {
            name: outcome_effects(
                with_observed,
                cleared(
                    np.array([change.get(b, 1.0) for b in data.battery_names])
                ),
            )
            for name, change in changes.items()
        }

    def _learn(self, data: AnalystData, rows: IntArray) -> _Stack:
        """Fit the three supply relations on ``rows``.

        The thermal supply returned gives, for each of the ``rows``
        hours, the thermal output offered at a price.
        """
        knots = self.settings.knots
        price = data.price_aud_per_mwh[rows]
        output = data.thermal_dispatch_mw[rows]
        _, day_index = np.unique(rows // HOURS_PER_DAY, return_inverse=True)
        shifts = (day_index[:, None] == np.arange(day_index.max() + 1)).astype(
            float
        )
        committed = data.thermal_committed_mw[rows]
        committed = committed - committed.mean()
        capacity = 0.0
        if self.shifter == COMMIT:
            capacity = _capacity_response(
                output, price, committed, knots, shifts
            )
        # Committed capacity moves the curve sideways: the price depends
        # on output net of the extra capacity offered.
        extra = capacity * committed
        position = output - extra
        price_fit = _MonotoneSpline.fit(position, price, knots, shifts)
        # Day shift and residual: the hour's price minus the curve.
        offset = price - price_fit.curve(position)
        span = float(position.max() - position.min()) or 1.0
        grid = np.linspace(
            float(position.min()) - span,
            float(position.max()) + THERMAL_GRID_REACH * span,
            THERMAL_GRID_POINTS,
        )
        # A tiny rise keeps the curve strictly increasing to invert it.
        curve = price_fit.curve(grid) + 1e-9 * np.arange(len(grid))
        # Thermal output cannot fall below zero (nor below the lowest
        # observation, just under it, so that hour can still clear).
        lowest = min(0.0, float(output.min()) - 1.0)

        def thermal(new_price: FloatArray) -> FloatArray:
            along: FloatArray = np.interp(new_price - offset, curve, grid)
            total: FloatArray = np.maximum(along + extra, lowest)
            return total

        wind_share = _dispatched_share(
            price,
            data.wind_available_mw[rows],
            data.wind_dispatch_mw[rows],
            knots,
        )
        solar_share = _dispatched_share(
            price,
            data.solar_available_mw[rows],
            data.solar_dispatch_mw[rows],
            knots,
        )

        flow = (data.import_mw - data.export_mw)[rows]
        free = (flow < data.import_limit_mw[rows] - LIMIT_TOLERANCE_MW) & (
            -flow < data.export_limit_mw[rows] - LIMIT_TOLERANCE_MW
        )
        gap = price - data.neighbour_price_aud_per_mwh[rows]
        import_fit = _MonotoneSpline.fit(
            gap[free], flow[free], knots, np.ones((int(free.sum()), 1))
        )

        def net_imports(new_gap: FloatArray) -> FloatArray:
            return import_fit.predict(new_gap, np.ones((len(new_gap), 1)))

        return _Stack(thermal, wind_share, solar_share, net_imports)


def _dispatched_share(
    price: FloatArray,
    available: FloatArray,
    dispatched: FloatArray,
    knots: int,
) -> Callable[[FloatArray], FloatArray]:
    """Learn the share of available output dispatched at each price.

    Hours with less than ``MIN_AVAILABLE_MW`` available are left out.
    """
    some = available > MIN_AVAILABLE_MW
    fit = _MonotoneSpline.fit(
        price[some],
        dispatched[some] / available[some],
        knots,
        np.ones((int(some.sum()), 1)),
    )

    def share(new_price: FloatArray) -> FloatArray:
        ones = np.ones((len(new_price), 1))
        return np.clip(fit.predict(new_price, ones), 0.0, 1.0)

    return share


def _capacity_response(
    output: FloatArray,
    price: FloatArray,
    committed: FloatArray,
    knots: int,
    shifts: FloatArray,
) -> float:
    """Sideways shift of the thermal curve per MW of committed capacity.

    The value that fits the observed prices best, between 0 and
    ``MAX_CAPACITY_RESPONSE``.
    """

    def misfit(response: float) -> float:
        position = output - response * committed
        fit = _MonotoneSpline.fit(position, price, knots, shifts)
        residual = price - fit.predict(position, shifts)
        return float(residual @ residual)

    result = optimize.minimize_scalar(
        misfit,
        bounds=(0.0, MAX_CAPACITY_RESPONSE),
        method="bounded",
        options={"xatol": CAPACITY_RESPONSE_TOLERANCE},
    )
    return float(result.x)


@dataclasses.dataclass(frozen=True)
class _MonotoneSpline:
    """Non-decreasing piecewise-linear function plus linear shifts."""

    knots: FloatArray
    coefficients: FloatArray
    flat_only: bool = False

    @classmethod
    def fit(
        cls,
        x: FloatArray,
        y: FloatArray,
        n_knots: int,
        shifts: FloatArray,
    ) -> _MonotoneSpline:
        """Fit by bounded least squares; slopes are non-negative.

        With too few observations to place the knots, the function is
        flat at the mean (zero without observations).
        """
        if len(x) < 2 * (n_knots + 2):
            level = float(np.mean(y)) if len(y) else 0.0
            return cls(np.empty(0), np.array([level]), flat_only=True)
        knots = spline_knots(x, n_knots)
        design = np.column_stack([shifts, segment_columns(x, knots)])
        lower = np.full(design.shape[1], -np.inf)
        lower[shifts.shape[1] :] = 0.0
        upper = np.full(design.shape[1], np.inf)
        return cls(knots, bounded_least_squares(design, y, lower, upper))

    def curve(self, x: FloatArray) -> FloatArray:
        """Evaluate the piecewise-linear part only, without shifts."""
        if self.flat_only:
            return np.zeros(len(x))
        n_segments = len(self.knots) + 1
        values: FloatArray = (
            segment_columns(x, self.knots) @ self.coefficients[-n_segments:]
        )
        return values

    def predict(self, x: FloatArray, shifts: FloatArray) -> FloatArray:
        """Evaluate at ``x`` with the given shift columns."""
        if self.flat_only:
            return np.full(len(x), self.coefficients[0])
        values: FloatArray = (
            np.column_stack([shifts, segment_columns(x, self.knots)])
            @ self.coefficients
        )
        return values


def _clearing_price(
    supply: Callable[[FloatArray], FloatArray],
    demand: FloatArray,
    floor: float,
    caps: FloatArray,
) -> FloatArray:
    """Price at which non-decreasing supply meets demand, by bisection.

    Where supply exceeds demand even at the floor, the price is the
    floor; where it falls short even at the cap, the cap.
    """
    low = np.full(len(demand), floor, dtype=np.float64)
    high = np.asarray(caps, dtype=np.float64).copy()
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        short = supply(middle) < demand
        low = np.where(short, middle, low)
        high = np.where(short, high, middle)
    price: FloatArray = 0.5 * (low + high)
    return price
