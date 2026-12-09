"""Moving-block bootstrap over whole days.

Resampling blocks of consecutive days keeps the dependence between
hours within each block (Künsch, 1989, The jackknife and the bootstrap
for general stationary observations, Annals of Statistics 17(3),
1217-1241).
"""

from __future__ import annotations

import numpy as np

from batsim.types import IntArray

HOURS_PER_DAY = 24


def block_rows(
    n_hours: int, block_days: int, rng: np.random.Generator
) -> IntArray:
    """Return the hours of one moving-block resample of whole days.

    Parameters
    ----------
    n_hours : int
        Hours in the period, a multiple of 24.
    block_days : int
        Days per block.
    rng : numpy.random.Generator
        Random stream of the bootstrap.

    Returns
    -------
    numpy.ndarray of int
        Hour indices of the resample, as many days as the period.
    """
    n_days = n_hours // HOURS_PER_DAY
    n_blocks = -(-n_days // block_days)
    starts = rng.integers(0, n_days - block_days + 1, size=n_blocks)
    days = (starts[:, None] + np.arange(block_days)).ravel()[:n_days]
    rows: IntArray = (
        days[:, None] * HOURS_PER_DAY + np.arange(HOURS_PER_DAY)
    ).ravel()
    return rows
