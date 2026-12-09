"""Response of thermal offers to forecast residual demand (scenario S2).

Thermal firms offer more of their capacity at low prices when they
expect high residual demand, mostly because more units are committed.
Following Karaduman (2021, Economics of grid-scale energy storage in
wholesale electricity markets, MIT CEEPR Working Paper 2021-005), firms'
offers are conditioned on forecast residual demand, and storage enters
"as a shock to the distribution of residual demand conditional on a
public signal": firms anticipate the batteries' operation.

Hours of the offer sample months are grouped by forecast residual
demand net of the batteries' operation into groups of equal size. In
each group, the response is the median thermal capacity offered at or
below a threshold price, minus the average of these medians over the
groups. In the simulation it moves the calibrated thermal offer stack
horizontally by that amount, so the calibrated stack stays the
average.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from batsim.config import OfferResponseConfig
from batsim.inputs.days import ExogenousInputs
from batsim.types import FloatArray


@dataclasses.dataclass(frozen=True)
class OfferResponse:
    """Shift of the thermal offer stack by forecast residual demand.

    Attributes
    ----------
    group_edges_mw : tuple of float
        Forecast residual demand at the boundaries between groups,
        rising, MW; one fewer than the groups.
    shifts_mw : tuple of float
        Horizontal shift of the thermal offer stack in each group, MW;
        positive values add capacity at the bottom of the stack.
    """

    group_edges_mw: tuple[float, ...]
    shifts_mw: tuple[float, ...]

    def __post_init__(self) -> None:
        """Check that there is one more shift than edges."""
        if len(self.shifts_mw) != len(self.group_edges_mw) + 1:
            raise ValueError("there must be one more shift than edges")
        if np.any(np.diff(self.group_edges_mw) < 0):
            raise ValueError("group edges must not fall")

    def shift_mw(self, residual_demand_mw: FloatArray) -> FloatArray:
        """Return the stack shift for each hour.

        Parameters
        ----------
        residual_demand_mw : numpy.ndarray of float
            Forecast residual demand net of the batteries' planned
            operation in each hour, MW.

        Returns
        -------
        numpy.ndarray of float
            Horizontal shift of the thermal offer stack, MW.
        """
        groups = np.searchsorted(
            self.group_edges_mw, residual_demand_mw, side="right"
        )
        shifts: FloatArray = np.asarray(self.shifts_mw)[groups]
        return shifts


def forecast_residual_demand_mw(inputs: ExogenousInputs) -> FloatArray:
    """Return forecast demand minus forecast wind and solar, MW.

    Parameters
    ----------
    inputs : ExogenousInputs
        Inputs of the period, with AEMO's forecasts.

    Returns
    -------
    numpy.ndarray of float
    """
    residual: FloatArray = (
        inputs.forecast_demand_mw
        - inputs.forecast_wind_available_mw
        - inputs.forecast_solar_available_mw
    )
    return residual


def calibrate_offer_response(
    hourly: pd.DataFrame,
    thermal_offers: pd.DataFrame,
    settings: OfferResponseConfig,
) -> OfferResponse:
    """Estimate the thermal offer response from observed offers.

    Forecast residual demand is net of the batteries' observed
    operation (discharging minus charging), which stands in for the
    operation firms anticipated.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Processed hourly inputs with the forecasts and battery
        dispatch.
    thermal_offers : pandas.DataFrame
        Thermal capacity offered at or below given prices, by hour.
    settings : OfferResponseConfig
        Number of groups and threshold price.

    Returns
    -------
    OfferResponse

    Raises
    ------
    ValueError
        If no capacity was recorded at the threshold price.
    """
    column = f"offered_at_or_below_{settings.cheap_price_aud_per_mwh:g}_mw"
    if column not in thermal_offers:
        raise ValueError(
            f"no thermal capacity recorded at or below "
            f"{settings.cheap_price_aud_per_mwh:g} AUD/MWh"
        )
    residual = (
        hourly["forecast_demand_mw"]
        - hourly["forecast_wind_available_mw"]
        - hourly["forecast_solar_available_mw"]
        - hourly["battery_discharge_mw"].fillna(0.0)
        + hourly["battery_charge_mw"].fillna(0.0)
    )
    frame = pd.DataFrame(
        {"residual": residual, "cheap": thermal_offers[column]}
    ).dropna()
    shares = np.arange(1, settings.n_groups) / settings.n_groups
    edges = np.quantile(frame["residual"].to_numpy(), shares)
    groups = np.searchsorted(edges, frame["residual"].to_numpy(), side="right")
    medians = frame["cheap"].groupby(groups).median()
    medians = medians.reindex(range(settings.n_groups))
    shifts = medians - medians.mean()
    return OfferResponse(
        group_edges_mw=tuple(float(edge) for edge in edges),
        shifts_mw=tuple(float(shift) for shift in shifts),
    )
