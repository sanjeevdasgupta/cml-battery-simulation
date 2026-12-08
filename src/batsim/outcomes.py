"""Outcomes on which the batteries' effect is measured.

Each outcome is an hourly series computed from observable data. The
effect of the battery fleet on an outcome is the average over all
hours of the outcome with batteries minus the outcome without them.
"""

from __future__ import annotations

import numpy as np

from batsim.types import FloatArray

MEAN_PRICE = "mean_price"
"""Average price, AUD/MWh."""

MEAN_CURTAILMENT = "mean_curtailment"
"""Average curtailment of wind and solar output, MW."""

NEGATIVE_PRICE_SHARE = "negative_price_share"
"""Share of hours with a price below zero."""

OUTCOMES = (MEAN_PRICE, MEAN_CURTAILMENT, NEGATIVE_PRICE_SHARE)


def curtailment_mw(
    wind_available_mw: FloatArray,
    solar_available_mw: FloatArray,
    wind_dispatch_mw: FloatArray,
    solar_dispatch_mw: FloatArray,
) -> FloatArray:
    """Return available wind and solar output that was not dispatched.

    Parameters
    ----------
    wind_available_mw, solar_available_mw : numpy.ndarray of float
        Output that could have been generated, MW.
    wind_dispatch_mw, solar_dispatch_mw : numpy.ndarray of float
        Output that was dispatched, MW.

    Returns
    -------
    numpy.ndarray of float
        Curtailment in each hour, MW.
    """
    curtailment: FloatArray = (
        wind_available_mw
        + solar_available_mw
        - wind_dispatch_mw
        - solar_dispatch_mw
    )
    return curtailment


def net_discharge_mw(
    charge_mw: FloatArray, discharge_mw: FloatArray
) -> FloatArray:
    """Return the fleet's discharging minus charging in each hour.

    Parameters
    ----------
    charge_mw, discharge_mw : numpy.ndarray of float
        Charging and discharging, MW, one row per hour and one column
        per battery.

    Returns
    -------
    numpy.ndarray of float
        Net discharge of all batteries together, MW.
    """
    net: FloatArray = discharge_mw.sum(axis=1) - charge_mw.sum(axis=1)
    return net


def hourly_outcome(
    outcome: str,
    price_aud_per_mwh: FloatArray,
    curtailment_mw: FloatArray,
) -> FloatArray:
    """Return the hourly series whose average defines an outcome.

    Parameters
    ----------
    outcome : str
        One of ``OUTCOMES``.
    price_aud_per_mwh : numpy.ndarray of float
        Hourly price, AUD/MWh.
    curtailment_mw : numpy.ndarray of float
        Hourly curtailment of wind and solar output, MW.

    Returns
    -------
    numpy.ndarray of float
        Hourly price, curtailment, or 1 for hours with a negative
        price and 0 otherwise.

    Raises
    ------
    ValueError
        If ``outcome`` is not known.
    """
    if outcome == MEAN_PRICE:
        return np.asarray(price_aud_per_mwh, dtype=np.float64)
    if outcome == MEAN_CURTAILMENT:
        return np.asarray(curtailment_mw, dtype=np.float64)
    if outcome == NEGATIVE_PRICE_SHARE:
        return (np.asarray(price_aud_per_mwh) < 0).astype(np.float64)
    raise ValueError(f"unknown outcome {outcome!r}")
