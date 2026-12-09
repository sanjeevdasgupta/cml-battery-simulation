"""Outcomes on which the batteries' effect is measured.

Each outcome is an hourly series computed from observable data, and
covers either every hour or only the evening peak. The effect of the
battery fleet on an outcome is the average over the outcome's hours
of the outcome with batteries minus the outcome without them.

The outcomes follow the literature on batteries' market effects:
average and evening prices (Butters, Dorsey and Gowrisankaran, 2025,
Soaking up the sun, Econometrica 93(3), 891-927,
https://doi.org/10.3982/ECTA20411; Lamp and Samano, 2021, Large-scale
battery storage, short-term market outcomes, and arbitrage,
https://www.econ.queensu.ca/sites/econ.queensu.ca/files/Lamp_Samano_batteries%5B1%5D.pdf),
and curtailment (Karaduman, 2021, MIT CEEPR Working Paper 2021-005).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from batsim.types import FloatArray

MEAN_PRICE = "mean_price"
"""Average price, AUD/MWh."""

MEAN_CURTAILMENT = "mean_curtailment"
"""Average curtailment of wind and solar output, MW."""

NEGATIVE_PRICE_SHARE = "negative_price_share"
"""Share of hours with a price below zero."""

EVENING_PEAK_PRICE = "evening_peak_price"
"""Average price from 18:00 to 21:00 NEM time, AUD/MWh."""

OUTCOMES = (
    MEAN_PRICE,
    MEAN_CURTAILMENT,
    NEGATIVE_PRICE_SHARE,
    EVENING_PEAK_PRICE,
)

EVENING_PEAK_HOURS = (18, 19, 20)
"""Hours of the day (start, NEM time) in the evening peak, following
Lamp and Samano's "evening peak load from 6pm to 9pm"."""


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
        price and 0 otherwise. Only the hours selected by
        :func:`outcome_hours` count towards the outcome.

    Raises
    ------
    ValueError
        If ``outcome`` is not known.
    """
    if outcome in (MEAN_PRICE, EVENING_PEAK_PRICE):
        return np.asarray(price_aud_per_mwh, dtype=np.float64)
    if outcome == MEAN_CURTAILMENT:
        return np.asarray(curtailment_mw, dtype=np.float64)
    if outcome == NEGATIVE_PRICE_SHARE:
        return (np.asarray(price_aud_per_mwh) < 0).astype(np.float64)
    raise ValueError(f"unknown outcome {outcome!r}")


def outcome_hours(
    outcome: str, timestamps: npt.NDArray[np.datetime64]
) -> npt.NDArray[np.bool_]:
    """Return which hours an outcome covers.

    Parameters
    ----------
    outcome : str
        One of ``OUTCOMES``.
    timestamps : numpy.ndarray of datetime64
        Start of each hour, NEM time.

    Returns
    -------
    numpy.ndarray of bool
        True for the hours over which the outcome is averaged: the
        evening peak hours for ``EVENING_PEAK_PRICE``, every hour
        otherwise.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    if outcome != EVENING_PEAK_PRICE:
        return np.ones(len(timestamps), dtype=bool)
    hour = timestamps.astype("datetime64[h]").astype(np.int64) % 24
    return np.isin(hour, EVENING_PEAK_HOURS)
