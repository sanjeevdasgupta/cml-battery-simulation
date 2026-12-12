"""Outcomes on which the batteries' effect is measured.

Every outcome is a single number computed from one period's hourly
market path: the price, and the wind and solar output available and
dispatched. The effect of the battery fleet on an outcome is its value
with the batteries minus its value without them, both computed over
the same hours.

The primary outcomes concern renewable integration:

- capture prices: the output-weighted average price wind or solar
  generators receive, sum(price * dispatched output) / sum(dispatched
  output). Hirth (2013, The market value of variable renewables,
  Energy Economics 38, 218-236) calls this "the price that VRE
  generators receive on the market (market value)";
- curtailment: available wind and solar output not dispatched
  (Karaduman, 2021, MIT CEEPR Working Paper 2021-005);
- renewable revenue per MWh available: sum(price * dispatched wind
  and solar output) / sum(available wind and solar output), which
  equals the combined capture price times the share of available
  output dispatched, so it moves with both prices and curtailment.

Capture rates (capture price relative to the average price, Hirth's
"value factor") are left out: the average price without batteries can
come close to zero in periods with many negative prices, which makes
the ratio, and any effect on it, unstable. The gap between capture
price and average price follows from those two outcomes.

The secondary outcomes describe the prices behind them: the average
and evening prices (Butters, Dorsey and Gowrisankaran, 2025, Soaking
up the sun, Econometrica 93(3), 891-927,
https://doi.org/10.3982/ECTA20411; Lamp and Samano, 2021, Large-scale
battery storage, short-term market outcomes, and arbitrage,
https://www.econ.queensu.ca/sites/econ.queensu.ca/files/Lamp_Samano_batteries%5B1%5D.pdf)
and the share of hours with a negative price.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from batsim.types import BoolArray, FloatArray, IntArray

SOLAR_CAPTURE_PRICE = "solar_capture_price"
"""Output-weighted average price of dispatched solar, AUD/MWh."""

WIND_CAPTURE_PRICE = "wind_capture_price"
"""Output-weighted average price of dispatched wind, AUD/MWh."""

MEAN_CURTAILMENT = "mean_curtailment"
"""Average curtailment of wind and solar output, MW."""

RENEWABLE_REVENUE = "renewable_revenue_per_mwh_available"
"""Market revenue of wind and solar per MWh of available output,
AUD/MWh."""

MEAN_PRICE = "mean_price"
"""Average price, AUD/MWh."""

EVENING_PEAK_PRICE = "evening_peak_price"
"""Average price from 18:00 to 21:00 NEM time, AUD/MWh."""

NEGATIVE_PRICE_SHARE = "negative_price_share"
"""Share of hours with a price below zero."""

PRIMARY_OUTCOMES = (
    SOLAR_CAPTURE_PRICE,
    WIND_CAPTURE_PRICE,
    MEAN_CURTAILMENT,
    RENEWABLE_REVENUE,
)
SECONDARY_OUTCOMES = (MEAN_PRICE, EVENING_PEAK_PRICE, NEGATIVE_PRICE_SHARE)
OUTCOMES = PRIMARY_OUTCOMES + SECONDARY_OUTCOMES

EVENING_PEAK_HOURS = (18, 19, 20)
"""Hours of the day (start, NEM time) in the evening peak, following
Lamp and Samano's "evening peak load from 6pm to 9pm"."""

HOURS_PER_DAY = 24


@dataclasses.dataclass(frozen=True)
class MarketPath:
    """The hourly market quantities every outcome is computed from.

    Attributes
    ----------
    timestamps : numpy.ndarray of datetime64[h]
        Start of each hour, NEM time.
    price_aud_per_mwh : numpy.ndarray of float
        Price, AUD/MWh.
    wind_available_mw, solar_available_mw : numpy.ndarray of float
        Output that could have been generated, MW.
    wind_dispatch_mw, solar_dispatch_mw : numpy.ndarray of float
        Output that was dispatched, MW.
    """

    timestamps: npt.NDArray[np.datetime64]
    price_aud_per_mwh: FloatArray
    wind_available_mw: FloatArray
    solar_available_mw: FloatArray
    wind_dispatch_mw: FloatArray
    solar_dispatch_mw: FloatArray

    @property
    def curtailment_mw(self) -> FloatArray:
        """Available wind and solar output not dispatched, MW."""
        return curtailment_mw(
            self.wind_available_mw,
            self.solar_available_mw,
            self.wind_dispatch_mw,
            self.solar_dispatch_mw,
        )

    def take(self, rows: IntArray | BoolArray) -> MarketPath:
        """Return the path restricted to (or resampled at) ``rows``."""
        return MarketPath(
            *(np.asarray(getattr(self, f.name))[rows] for f in _FIELDS)
        )

    def where(self, mask: BoolArray, other: MarketPath) -> MarketPath:
        """Take this path in hours of ``mask`` and ``other`` elsewhere."""
        return MarketPath(
            self.timestamps,
            *(
                np.where(mask, getattr(self, f.name), getattr(other, f.name))
                for f in _FIELDS[1:]
            ),
        )

    def without_battery_changes(
        self,
        price_change: FloatArray,
        wind_curtailment_change: FloatArray,
        solar_curtailment_change: FloatArray,
    ) -> MarketPath:
        """Return the path with estimated battery-induced changes removed.

        Parameters
        ----------
        price_change : numpy.ndarray of float
            Estimated change in each hour's price caused by the
            batteries, AUD/MWh.
        wind_curtailment_change, solar_curtailment_change : numpy.ndarray
            Estimated change in each hour's curtailment caused by the
            batteries, MW.

        Returns
        -------
        MarketPath
            Price minus its change; dispatch plus the change in
            curtailment, kept between zero and the available output.
        """
        return dataclasses.replace(
            self,
            price_aud_per_mwh=self.price_aud_per_mwh - price_change,
            wind_dispatch_mw=np.clip(
                self.wind_dispatch_mw + wind_curtailment_change,
                0.0,
                self.wind_available_mw,
            ),
            solar_dispatch_mw=np.clip(
                self.solar_dispatch_mw + solar_curtailment_change,
                0.0,
                self.solar_available_mw,
            ),
        )


_FIELDS = dataclasses.fields(MarketPath)


def _ratio(numerator: FloatArray, denominator: FloatArray) -> float:
    """Sum of ``numerator`` over sum of ``denominator``; NaN if zero."""
    total = float(denominator.sum())
    return float(numerator.sum()) / total if total > 0 else float("nan")


def _solar_capture(path: MarketPath) -> float:
    return _ratio(
        path.price_aud_per_mwh * path.solar_dispatch_mw,
        path.solar_dispatch_mw,
    )


def _wind_capture(path: MarketPath) -> float:
    return _ratio(
        path.price_aud_per_mwh * path.wind_dispatch_mw, path.wind_dispatch_mw
    )


def _mean_price(path: MarketPath) -> float:
    return float(path.price_aud_per_mwh.mean())


def _evening_peak_price(path: MarketPath) -> float:
    peak = evening_peak(path.timestamps)
    if not peak.any():
        return float("nan")
    return float(path.price_aud_per_mwh[peak].mean())


def _renewable_revenue(path: MarketPath) -> float:
    dispatched = path.wind_dispatch_mw + path.solar_dispatch_mw
    return _ratio(
        path.price_aud_per_mwh * dispatched,
        path.wind_available_mw + path.solar_available_mw,
    )


_DEFINITIONS: dict[str, Callable[[MarketPath], float]] = {
    SOLAR_CAPTURE_PRICE: _solar_capture,
    WIND_CAPTURE_PRICE: _wind_capture,
    MEAN_CURTAILMENT: lambda p: float(p.curtailment_mw.mean()),
    RENEWABLE_REVENUE: _renewable_revenue,
    MEAN_PRICE: _mean_price,
    EVENING_PEAK_PRICE: _evening_peak_price,
    NEGATIVE_PRICE_SHARE: lambda p: float((p.price_aud_per_mwh < 0).mean()),
}


def outcome_value(outcome: str, path: MarketPath) -> float:
    """Return the value of one outcome over a market path.

    Parameters
    ----------
    outcome : str
        One of ``OUTCOMES``.
    path : MarketPath
        Hourly market quantities.

    Returns
    -------
    float
        The outcome; not a number if it is undefined on the path (a
        capture price without any dispatched output).

    Raises
    ------
    ValueError
        If ``outcome`` is not known.
    """
    if outcome not in _DEFINITIONS:
        raise ValueError(f"unknown outcome {outcome!r}")
    return _DEFINITIONS[outcome](path)


def outcome_effects(
    with_batteries: MarketPath, without: MarketPath
) -> dict[str, float]:
    """Return every outcome with the batteries minus without them.

    Parameters
    ----------
    with_batteries, without : MarketPath
        Paths over the same hours with and without the batteries.

    Returns
    -------
    dict of str to float
        Effect on each outcome, keyed by outcome, in ``OUTCOMES``
        order.
    """
    return {
        outcome: outcome_value(outcome, with_batteries)
        - outcome_value(outcome, without)
        for outcome in OUTCOMES
    }


def outcome_hours(
    outcome: str, timestamps: npt.NDArray[np.datetime64]
) -> BoolArray:
    """Return the hours an outcome is computed over.

    Parameters
    ----------
    outcome : str
        One of ``OUTCOMES``.
    timestamps : numpy.ndarray of datetime64
        Start of each hour, NEM time.

    Returns
    -------
    numpy.ndarray of bool
        The evening peak hours for ``EVENING_PEAK_PRICE``, every hour
        otherwise.

    Raises
    ------
    ValueError
        If ``outcome`` is not known.
    """
    if outcome not in _DEFINITIONS:
        raise ValueError(f"unknown outcome {outcome!r}")
    if outcome == EVENING_PEAK_PRICE:
        return evening_peak(timestamps)
    return np.ones(len(timestamps), dtype=bool)


def evening_peak(timestamps: npt.NDArray[np.datetime64]) -> BoolArray:
    """Return which hours start in the evening peak (NEM time)."""
    hour = timestamps.astype("datetime64[h]").astype(np.int64) % HOURS_PER_DAY
    peak: BoolArray = np.isin(hour, EVENING_PEAK_HOURS)
    return peak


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
