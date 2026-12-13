"""Learned thermal supply, adapted from Butters et al. (2025).

Butters, Dorsey and Gowrisankaran (2025, Soaking up the sun: Battery
investment, renewable energy, and market equilibrium, Econometrica
93(3), 891-927, Section 3.2) learn a supply relationship for
dispatchable generators with three features kept here:

- day-specific curves: each day's curve is fitted on a window of that
  day and the days before it. Butters et al. use a week; their curve
  has five parameters, while the spline here has one per knot, and a
  window of four weeks (set in the configuration) fits the steep top
  of the stack better;
- ramping: more output last hour makes more capacity available now,
  so the curve shifts towards more output;
- supply shocks: each hour's deviation from the curve is backed out
  from the observed price and kept when the market is cleared again
  without batteries. Butters et al. read it as a change in available
  capacity, which shifts the curve sideways (``"capacity"``). Here it
  can instead be kept as a shift in price (``"price"``), the default
  in the study configuration: when the shocks are changes in offer
  prices, a sideways shift on a flat stack turns a small price change
  into a large change in output and the re-cleared prices go wrong.

Their functional form, a curve in spare capacity from the commodity
storage literature (Pirrong, 2012) that rises without bound as output
nears capacity, is not used: the thermal stack here has a long flat
middle and spare capacity at its top, and that form placed the
capacity limit inside the range of the data. Butters et al. note that
monotone non-parametric specifications are possible instead (their
footnote 22); each day's curve here is a non-decreasing piecewise-
linear spline in thermal output. In the commitment variant, committed
thermal capacity also shifts the curve sideways.

Each hour's curve is the curve of its day evaluated at the position

    output - ramping * (lag - mean lag) - commitment * (committed - mean)

so the price rises with output, falls with last hour's output and with
committed capacity. Ramping and commitment coefficients are fitted
once for the period, with a shift per day; the curves are then fitted
per window with those coefficients.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import optimize

from batsim.estimators.fitting import (
    bounded_least_squares,
    segment_columns,
    spline_knots,
)
from batsim.types import FloatArray, IntArray

CAPACITY = "capacity"
PRICE = "price"
SHOCKS = (CAPACITY, PRICE)
MAX_RAMPING = 1.0
"""Largest shift of the curve per MW of last hour's output."""
MAX_COMMITMENT = 2.0
"""Largest shift of the curve per MW of committed capacity."""
COEFFICIENT_TOLERANCE = 0.01
GRID_POINTS = 2001
GRID_REACH = 2.0
"""Each curve is inverted on a grid reaching this many times the
observed range above the highest position (and once that range below
the lowest); it extends linearly beyond the data."""
RISE = 1e-9
"""Rise per grid point that keeps a curve strictly increasing, so that
it can be inverted; it leaves flat stretches flat for all purposes."""


@dataclasses.dataclass(frozen=True)
class ThermalSupply:
    """Learned thermal supply in each hour.

    Attributes
    ----------
    grids, curves : numpy.ndarray of float
        For each day's curve, positions and prices on a grid, one row
        per curve.
    curve_of_hour : numpy.ndarray of int
        Row of each hour's curve.
    shock : numpy.ndarray of float
        Each hour's shock: MW of position for ``"capacity"``, AUD/MWh
        for ``"price"``.
    shock_kind : str
        ``"capacity"`` or ``"price"``.
    ramping : float
        Shift of the curve per MW of last hour's output.
    mean_lag : float
        Mean of last hour's output in the fitting data, MW.
    commitment_shift : numpy.ndarray of float
        Shift of each hour's curve from committed capacity, MW.
    lowest_mw : float
        Least thermal output offered, MW.
    """

    grids: FloatArray
    curves: FloatArray
    curve_of_hour: IntArray
    shock: FloatArray
    shock_kind: str
    ramping: float
    mean_lag: float
    commitment_shift: FloatArray
    lowest_mw: float

    @property
    def uses_lag(self) -> bool:
        """Whether the offer depends on last hour's output."""
        return self.ramping > 0

    def offered(self, price: FloatArray, lag_mw: FloatArray) -> FloatArray:
        """Thermal output offered at ``price`` in each hour, MW."""
        target = price - self.shock if self.shock_kind == PRICE else price
        position = np.empty(len(price))
        for k in np.unique(self.curve_of_hour):
            hours = self.curve_of_hour == k
            position[hours] = np.interp(
                target[hours], self.curves[k], self.grids[k]
            )
        if self.shock_kind == CAPACITY:
            position = position + self.shock
        output = (
            position
            + self.ramping * (lag_mw - self.mean_lag)
            + self.commitment_shift
        )
        offered: FloatArray = np.maximum(output, self.lowest_mw)
        return offered


def fit_thermal_supply(
    price: FloatArray,
    output: FloatArray,
    lag: FloatArray,
    day: IntArray,
    window_days: int,
    knots: int,
    shock_kind: str,
    committed: FloatArray | None = None,
) -> ThermalSupply:
    """Fit the day-specific thermal curves and each hour's shock.

    Parameters
    ----------
    price : numpy.ndarray of float
        Observed price of each hour, AUD/MWh.
    output : numpy.ndarray of float
        Observed thermal output of each hour, MW.
    lag : numpy.ndarray of float
        Observed thermal output of the hour before, MW.
    day : numpy.ndarray of int
        Day of each hour.
    window_days : int
        Days each day's curve is fitted on: that day and the ones
        before it.
    knots : int
        Interior knots of each day's curve.
    shock_kind : str
        ``"capacity"`` or ``"price"``.
    committed : numpy.ndarray of float, optional
        Committed thermal capacity of each hour, MW, for the
        commitment variant.

    Returns
    -------
    ThermalSupply
        Curves and shocks of every hour.
    """
    if shock_kind not in SHOCKS:
        raise ValueError(f"unknown shock {shock_kind!r}")
    days, day_index = np.unique(day, return_inverse=True)
    shifts = (day_index[:, None] == np.arange(len(days))).astype(float)
    mean_lag = float(lag.mean())
    lag_c = lag - mean_lag
    zero = np.zeros(len(output))
    ramping = _coefficient(price, output, lag_c, shifts, knots, MAX_RAMPING)
    commitment = 0.0
    committed_c = zero
    if committed is not None:
        committed_c = committed - committed.mean()
        commitment = _coefficient(
            price,
            output - ramping * lag_c,
            committed_c,
            shifts,
            knots,
            MAX_COMMITMENT,
        )
    commitment_shift = commitment * committed_c
    position = output - ramping * lag_c - commitment_shift
    grids, curves = [], []
    for d in days:
        window = (day > d - window_days) & (day <= d)
        grid, curve = _window_curve(position[window], price[window], knots)
        grids.append(grid)
        curves.append(curve)
    grid_rows, curve_rows = np.array(grids), np.array(curves)
    shock = np.empty(len(price))
    for k in range(len(days)):
        hours = day_index == k
        if shock_kind == PRICE:
            shock[hours] = price[hours] - np.interp(
                position[hours], grid_rows[k], curve_rows[k]
            )
        else:
            shock[hours] = position[hours] - np.interp(
                price[hours], curve_rows[k], grid_rows[k]
            )
    return ThermalSupply(
        grid_rows,
        curve_rows,
        day_index,
        shock,
        shock_kind,
        ramping,
        mean_lag,
        commitment_shift,
        min(0.0, float(output.min()) - 1.0),
    )


def _window_curve(
    position: FloatArray, price: FloatArray, knots: int
) -> tuple[FloatArray, FloatArray]:
    """Fit one non-decreasing curve; return it on a grid."""
    span = float(position.max() - position.min()) or 1.0
    grid = np.linspace(
        float(position.min()) - span,
        float(position.max()) + GRID_REACH * span,
        GRID_POINTS,
    )
    ones = np.ones((len(position), 1))
    coefficients, kept = _fit_curve(position, price, knots, ones)
    curve = (
        coefficients[0]
        + segment_columns(grid, kept) @ coefficients[1:]
        + RISE * np.arange(GRID_POINTS)
    )
    return grid, curve


def _fit_curve(
    x: FloatArray, y: FloatArray, knots: int, shifts: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Fit shifts plus a non-decreasing spline in ``x``.

    Returns the coefficients (shifts first, then slopes) and the knots.
    """
    kept = spline_knots(x, knots)
    design = np.column_stack([shifts, segment_columns(x, kept)])
    lower = np.full(design.shape[1], -np.inf)
    lower[shifts.shape[1] :] = 0.0
    upper = np.full(design.shape[1], np.inf)
    return bounded_least_squares(design, y, lower, upper), kept


def _coefficient(
    price: FloatArray,
    output: FloatArray,
    shifter: FloatArray,
    shifts: FloatArray,
    knots: int,
    largest: float,
) -> float:
    """Sideways shift of the curve per MW of ``shifter`` that fits best.

    Fitted once for the period, with a shift per day, between 0 and
    ``largest``.
    """

    def misfit(coefficient: float) -> float:
        position = output - coefficient * shifter
        coefficients, kept = _fit_curve(position, price, knots, shifts)
        design = np.column_stack([shifts, segment_columns(position, kept)])
        residual = price - design @ coefficients
        return float(residual @ residual)

    result = optimize.minimize_scalar(
        misfit,
        bounds=(0.0, largest),
        method="bounded",
        options={"xatol": COEFFICIENT_TOLERANCE},
    )
    return float(result.x)
