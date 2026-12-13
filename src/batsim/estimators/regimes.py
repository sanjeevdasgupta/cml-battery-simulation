"""Supply regimes: periods in which one supply curve explains prices.

Sánchez Canales et al. (2025, An empirical estimate of the electricity
supply curve from market outcomes, arXiv:2511.23068) estimate the
supply curve "within a well-defined supply regime" and find the regimes
by segmenting the time series into contiguous periods with the pruned
exact linear time algorithm (PELT; Killick, Fearnhead and Eckley, 2012,
Journal of the American Statistical Association 107(500), 1590-1598).
Their effect-driven variant, used here, measures how well one curve
fits a candidate period: the segment cost is the sum of squared
residuals of a monotone piecewise-linear fit of the price on load,
with at most two breakpoints, and periods are whole days.

The paper picks the number of regimes by how much of the variation
over six years they explain. Over the few months of one simulated
period that threshold would give one regime per few days, so the
penalty per regime here is the Bayesian information criterion's: the
number of parameters of one segment's fit times the residual variance
times the log of the number of hours. The residual variance is taken
from fits on consecutive blocks of the minimum regime length, so that
differences between regimes do not inflate it. A minimum regime length
keeps enough hours in each regime for a regime-specific curve.
"""

from __future__ import annotations

import numpy as np

from batsim.estimators.fitting import (
    bounded_least_squares,
    segment_columns,
    spline_knots,
)
from batsim.types import FloatArray, IntArray

HOURS_PER_DAY = 24
BREAKPOINTS = 2
"""Breakpoints of the curve fitted to judge a candidate regime, as in
the paper's effect-driven specifications."""


def supply_regimes(
    price: FloatArray, load: FloatArray, day: IntArray, min_days: int
) -> IntArray:
    """Assign every hour to a supply regime of whole, contiguous days.

    Parameters
    ----------
    price : numpy.ndarray of float
        Observed price in each hour, AUD/MWh.
    load : numpy.ndarray of float
        Load the other generators meet in each hour, MW.
    day : numpy.ndarray of int
        Day of each hour; hours of a day are contiguous and days rise.
    min_days : int
        Fewest days in a regime.

    Returns
    -------
    numpy.ndarray of int
        Regime of each hour, numbered from 0 in time order.
    """
    days, first = np.unique(day, return_index=True)
    n_days = len(days)
    bounds = np.append(first, len(day))
    if n_days < 2 * min_days:
        return np.zeros(len(day), dtype=np.int64)
    costs: dict[tuple[int, int], float] = {}

    def cost(start: int, stop: int) -> float:
        """Misfit of one curve over days ``start`` to ``stop - 1``."""
        key = (start, stop)
        if key not in costs:
            rows = slice(bounds[start], bounds[stop])
            costs[key] = _misfit(price[rows], load[rows])
        return costs[key]

    blocks = range(0, n_days - min_days + 1, min_days)
    variance = sum(
        cost(start, min(start + min_days, n_days)) for start in blocks
    ) / len(day)
    penalty = (BREAKPOINTS + 2) * variance * np.log(len(day))
    # PELT: best[t] is the least total cost of the first t days.
    best = {0: -penalty}
    previous = {0: 0}
    candidates = [0]
    for stop in range(min_days, n_days + 1):
        admissible = [s for s in candidates if stop - s >= min_days]
        totals = {s: best[s] + cost(s, stop) + penalty for s in admissible}
        start = min(totals, key=lambda s: totals[s])
        best[stop] = totals[start]
        previous[stop] = start
        candidates = [
            s
            for s in candidates
            if stop - s < min_days or best[s] + cost(s, stop) <= best[stop]
        ]
        candidates.append(stop)
    changes = []
    stop = n_days
    while stop > 0:
        changes.append(stop)
        stop = previous[stop]
    regime_of_day = np.searchsorted(
        sorted(changes), np.arange(n_days), "right"
    )
    regimes: IntArray = np.repeat(regime_of_day, np.diff(bounds))
    return regimes


def _misfit(price: FloatArray, load: FloatArray) -> float:
    """Sum of squared residuals of a monotone piecewise-linear fit."""
    knots = spline_knots(load, BREAKPOINTS)
    design = np.column_stack(
        [np.ones(len(load)), segment_columns(load, knots)]
    )
    lower = np.zeros(design.shape[1])
    lower[0] = -np.inf
    upper = np.full(design.shape[1], np.inf)
    coefficients = bounded_least_squares(design, price, lower, upper)
    residual = price - design @ coefficients
    return float(residual @ residual)
