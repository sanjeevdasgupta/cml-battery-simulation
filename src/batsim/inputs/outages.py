"""Unplanned outages of thermal units (scenario S1).

Each thermal unit follows two independent two-state Markov chains,
one for full and one for partial unplanned outages: "The most
parsimonious model of the outages of a given generator is via a
two-state Markov model" (Deakin, Greenwood, Brayshaw and Bloomfield,
2022, Comparing generator unavailability models with empirical
distributions from open energy datasets, arXiv:2203.02439, Section
II-B, https://arxiv.org/abs/2203.02439). A chain that is out of
service a share ``r`` of the time, with mean time to repair ``m``
hours, returns to service with probability ``1 / m`` in each hour and
fails with probability ``r / ((1 - r) m)``. Each chain starts in a
state drawn from its long-run share.

The thermal offer stack represents the fleet as a price curve, not
individual plants, so outaged capacity cannot be placed within it.
Each hour, every block of the stack loses the share of fleet capacity
that is out of service; must-run output is not affected.
"""

from __future__ import annotations

import numpy as np

from batsim.config import OutageConfig
from batsim.types import FloatArray


def outage_share(
    unit_capacities_mw: FloatArray,
    n_hours: int,
    outages: OutageConfig,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw the share of thermal capacity out of service in each hour.

    Parameters
    ----------
    unit_capacities_mw : numpy.ndarray of float
        Capacity of each thermal unit, MW.
    n_hours : int
        Number of hours.
    outages : OutageConfig
        Outage shares, partial derating and mean times to repair.
    rng : numpy.random.Generator
        Random stream for the outages.

    Returns
    -------
    numpy.ndarray of float
        Out-of-service share of total thermal capacity, between 0 and
        1, one entry per hour.
    """
    capacities = np.asarray(unit_capacities_mw, dtype=np.float64)
    full_out = _two_state_chain(
        len(capacities),
        n_hours,
        outages.full_outage_share,
        outages.full_mean_repair_hours,
        rng,
    )
    partial_out = _two_state_chain(
        len(capacities),
        n_hours,
        outages.partial_outage_share,
        outages.partial_mean_repair_hours,
        rng,
    )
    lost = np.where(
        full_out, 1.0, np.where(partial_out, outages.partial_derating, 0.0)
    )
    share: FloatArray = lost @ capacities / capacities.sum()
    return share


def _two_state_chain(
    n_units: int,
    n_hours: int,
    outage_share: float,
    mean_repair_hours: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate out-of-service states, shape (hours, units)."""
    repair = 1.0 / mean_repair_hours
    failure = outage_share / (1.0 - outage_share) * repair
    states = np.empty((n_hours, n_units), dtype=bool)
    out = rng.random(n_units) < outage_share
    draws = rng.random((n_hours, n_units))
    for hour in range(n_hours):
        states[hour] = out
        out = np.where(out, draws[hour] >= repair, draws[hour] < failure)
    return states
