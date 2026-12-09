"""Thermal offer stack calibrated to the empirical price curve.

The thermal fleet is represented by the price curve fitted to thermal
net load over the data period (:mod:`batsim.calibration.supply_curve`),
at the average level of the day effects. Must-run output, the low
quantile of observed thermal output, runs whatever the price and is
not offered. The capacity above it is offered in blocks, one for each
curve segment, so the offer stack traces the curve. Above the highest
thermal net load observed, the curve keeps the slope it has at that
point, up to the thermal capacity.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from batsim.calibration.supply_curve import (
    PriceCurveFit,
    fit_price_curve,
    thermal_net_load,
)
from batsim.config import DataConfig, ThermalSupplyConfig
from batsim.data.prepare import THERMAL, data_period
from batsim.market.offers import ThermalBlock
from batsim.types import FloatArray


@dataclasses.dataclass(frozen=True)
class ThermalSupply:
    """Calibrated thermal fleet.

    Attributes
    ----------
    must_run_mw : float
        Output that runs regardless of price, MW.
    blocks : tuple of ThermalBlock
        Offer stack of the capacity above must-run output.
    """

    must_run_mw: float
    blocks: tuple[ThermalBlock, ...]


def steepened(
    supply: ThermalSupply,
    factor: float,
    pivot_output_mw: float,
    price_floor_aud_per_mwh: float,
) -> ThermalSupply:
    """Return the thermal stack with its price slope multiplied.

    The stack rotates around its price at ``pivot_output_mw``: offers
    below that output become cheaper and offers above it dearer, each
    by ``factor`` times their distance from the pivot price. Prices
    are kept at or above the price floor.

    Parameters
    ----------
    supply : ThermalSupply
        Calibrated thermal fleet.
    factor : float
        Factor applied to the slope, for example 1.5.
    pivot_output_mw : float
        Thermal output, must-run included, at which the price is kept,
        MW.
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.

    Returns
    -------
    ThermalSupply
    """
    blocks = supply.blocks
    ends = np.cumsum([block.capacity_mw for block in blocks])
    starts = ends - np.array([block.capacity_mw for block in blocks])
    position = pivot_output_mw - supply.must_run_mw
    index = int(np.clip(np.searchsorted(ends, position), 0, len(blocks) - 1))
    block = blocks[index]
    share = float(
        np.clip((position - starts[index]) / block.capacity_mw, 0.0, 1.0)
    )
    pivot = block.price_start_aud_per_mwh + share * (
        block.price_end_aud_per_mwh - block.price_start_aud_per_mwh
    )

    def rotated(price: float) -> float:
        return max(pivot + factor * (price - pivot), price_floor_aud_per_mwh)

    return ThermalSupply(
        must_run_mw=supply.must_run_mw,
        blocks=tuple(
            dataclasses.replace(
                block,
                price_start_aud_per_mwh=rotated(block.price_start_aud_per_mwh),
                price_end_aud_per_mwh=rotated(block.price_end_aud_per_mwh),
            )
            for block in blocks
        ),
    )


def calibrate_thermal_supply(
    hourly: pd.DataFrame, data: DataConfig, supply: ThermalSupplyConfig
) -> ThermalSupply:
    """Build the thermal offer stack from the data period.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs indexed by hour start.
    data : DataConfig
        Data period.
    supply : ThermalSupplyConfig
        Curve form, must-run quantile and thermal capacity.

    Returns
    -------
    ThermalSupply
    """
    period = data_period(hourly, data)
    fit, load = _fit_curve(period, supply)
    level = float(fit.day_effects.mean())
    must_run = float(
        period["thermal_dispatch_mw"].quantile(supply.must_run_quantile)
    )
    top = float(load.max())
    if not must_run < min(top, supply.capacity_mw):
        raise ValueError("must-run output exceeds the fitted range")

    def offer_price(quantity_mw: FloatArray) -> FloatArray:
        within = np.minimum(quantity_mw, top)
        slope = float(np.diff(fit.curve(np.array([top - 1.0, top])))[0])
        above = np.maximum(quantity_mw - top, 0.0)
        return fit.curve(within) + level + slope * above

    bounds = _block_bounds(
        load.to_numpy(),
        supply.curve_segments,
        must_run,
        top,
        supply.capacity_mw,
    )
    prices = offer_price(bounds)
    blocks = tuple(
        ThermalBlock(
            name=f"thermal_{number}",
            capacity_mw=float(upper - lower),
            price_start_aud_per_mwh=float(start),
            price_end_aud_per_mwh=float(end),
        )
        for number, (lower, upper, start, end) in enumerate(
            zip(bounds[:-1], bounds[1:], prices[:-1], prices[1:], strict=True),
            start=1,
        )
    )
    return ThermalSupply(must_run_mw=must_run, blocks=blocks)


def thermal_unit_capacities(units: pd.DataFrame) -> tuple[float, ...]:
    """Return the capacity of every thermal unit, MW.

    Parameters
    ----------
    units : pandas.DataFrame
        Processed unit list with ``category`` and ``capacity_mw``.
    """
    thermal = units.loc[units["category"] == THERMAL, "capacity_mw"]
    return tuple(float(value) for value in thermal.dropna())


def thermal_price_shocks(
    hourly: pd.DataFrame, data: DataConfig, supply: ThermalSupplyConfig
) -> pd.Series:
    """Return the part of each hour's price the thermal curve misses.

    The shock is the observed price minus the fitted curve at the
    hour's thermal net load, at the average level of the day effects,
    so it includes how far the day's level differs from the average.
    Following Hirth (2026, Section 4.4), it is kept as an exogenous
    hourly price component.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs indexed by hour start.
    data : DataConfig
        Data period.
    supply : ThermalSupplyConfig
        Curve form and number of segments.

    Returns
    -------
    pandas.Series
        Price shock in each hour of the data period, AUD/MWh.
    """
    period = data_period(hourly, data)
    fit, load = _fit_curve(period, supply)
    level = float(fit.day_effects.mean())
    curve = fit.curve(load.to_numpy()) + level
    return (period["price_aud_per_mwh"] - curve).rename(
        "price_shock_aud_per_mwh"
    )


def _fit_curve(
    period: pd.DataFrame, supply: ThermalSupplyConfig
) -> tuple[PriceCurveFit, pd.Series]:
    """Fit the price curve of thermal net load over the period."""
    load = thermal_net_load(period)
    fit = fit_price_curve(
        period["price_aud_per_mwh"],
        load,
        supply.curve_form,
        supply.curve_segments,
    )
    return fit, load


def _block_bounds(
    load_mw: FloatArray,
    segments: int,
    must_run_mw: float,
    top_mw: float,
    capacity_mw: float,
) -> FloatArray:
    """Return block boundaries: quantiles of load above must-run output.

    The boundaries are the quantiles that define the piecewise-linear
    segments, kept where they lie between must-run output and the
    smaller of the highest load and the capacity, with must-run
    output, the highest load and the capacity added.
    """
    quantiles = np.quantile(load_mw, np.linspace(0.0, 1.0, segments + 1))
    end_of_fit = min(top_mw, capacity_mw)
    inner = quantiles[(quantiles > must_run_mw) & (quantiles < end_of_fit)]
    bounds = np.concatenate([[must_run_mw], inner, [end_of_fit, capacity_mw]])
    return np.unique(bounds)
