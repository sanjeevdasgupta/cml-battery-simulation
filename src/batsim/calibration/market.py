"""Market components calibrated to historical data."""

from __future__ import annotations

import dataclasses

import pandas as pd

from batsim.agents.battery import Battery
from batsim.calibration.batteries import calibrate_battery_fleet
from batsim.calibration.interconnector import calibrate_interconnector
from batsim.calibration.offer_response import (
    OfferResponse,
    calibrate_offer_response,
)
from batsim.calibration.renewables import (
    RenewableOffers,
    calibrate_renewable_offers,
)
from batsim.calibration.thermal import (
    ThermalSupply,
    calibrate_thermal_supply,
    steepened,
    thermal_price_shocks,
    thermal_unit_capacities,
)
from batsim.config import SimConfig
from batsim.data.prepare import ProcessedData, data_period
from batsim.inputs.days import InputDays, load_input_days
from batsim.market.offers import InterconnectorLink


@dataclasses.dataclass(frozen=True)
class CalibratedMarket:
    """Market components calibrated once and shared by all replications.

    Attributes
    ----------
    thermal : ThermalSupply
        Must-run output and offer stack of the thermal fleet.
    thermal_unit_capacities_mw : tuple of float
        Capacity of each thermal unit, for unit outages.
    interconnector : InterconnectorLink
        Limits and price margins of the link to the neighbour.
    renewables : RenewableOffers
        Offer curves of wind and solar.
    batteries : tuple of Battery
        Battery fleet, one aggregate battery per duration group.
    offer_response : OfferResponse
        Shift of the thermal offer stack by forecast residual demand.
    """

    thermal: ThermalSupply
    thermal_unit_capacities_mw: tuple[float, ...]
    interconnector: InterconnectorLink
    renewables: RenewableOffers
    batteries: tuple[Battery, ...]
    offer_response: OfferResponse


def calibrate_market(
    config: SimConfig, processed: ProcessedData
) -> CalibratedMarket:
    """Calibrate the market components to the processed hourly data.

    With reserves on, the batteries take the cost of cycling fitted
    with reserves modelled. With a steep supply curve, the thermal
    stack is steepened around the median observed thermal output.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    processed : ProcessedData
        Processed hourly inputs, unit list and renewable offers.

    Returns
    -------
    CalibratedMarket
    """
    hourly = processed.hourly
    thermal = calibrate_thermal_supply(
        hourly, config.data, config.thermal_supply
    )
    if config.steep_supply.enabled:
        median_output = data_period(hourly, config.data)[
            "thermal_dispatch_mw"
        ].median()
        thermal = steepened(
            thermal,
            config.steep_supply.slope_factor,
            float(median_output),
            config.market.price_floor_aud_per_mwh,
        )
    batteries = calibrate_battery_fleet(processed.units, config.battery_fleet)
    if config.reserves.enabled:
        batteries = tuple(
            dataclasses.replace(
                battery,
                degradation_cost_aud_per_mwh=(
                    config.reserves.degradation_cost_aud_per_mwh
                ),
            )
            for battery in batteries
        )
    return CalibratedMarket(
        thermal=thermal,
        thermal_unit_capacities_mw=thermal_unit_capacities(processed.units),
        interconnector=calibrate_interconnector(
            hourly, config.data, config.interconnector
        ),
        renewables=calibrate_renewable_offers(
            processed.renewable_offers, config.renewables.offer_steps
        ),
        batteries=batteries,
        offer_response=calibrate_offer_response(
            hourly, processed.thermal_offers, config.offer_response
        ),
    )


def build_input_days(config: SimConfig, processed: ProcessedData) -> InputDays:
    """Collect the historical days, with each hour's price shock.

    Each hour's reserve limits are the capacity the real battery fleet
    had enabled to raise and to lower, with the regulation share of
    each.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    processed : ProcessedData
        Processed hourly inputs.

    Returns
    -------
    InputDays
    """
    shocks = thermal_price_shocks(
        processed.hourly, config.data, config.thermal_supply
    )
    hourly = processed.hourly.join(shocks).assign(
        raise_limit_mw=processed.hourly["battery_raise_mw"],
        lower_limit_mw=processed.hourly["battery_lower_mw"],
        raise_regulation_share=_share(
            processed.hourly["battery_raise_regulation_mw"],
            processed.hourly["battery_raise_mw"],
        ),
        lower_regulation_share=_share(
            processed.hourly["battery_lower_regulation_mw"],
            processed.hourly["battery_lower_mw"],
        ),
    )
    return load_input_days(hourly, config.data, config.simulation.n_days)


def _share(part: pd.Series, total: pd.Series) -> pd.Series:
    """Return ``part / total``, zero where the total is zero."""
    share: pd.Series = (part / total.where(total > 0)).fillna(0.0).clip(0, 1)
    return share
