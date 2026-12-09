"""Market components calibrated to historical data."""

from __future__ import annotations

import dataclasses

import pandas as pd

from batsim.agents.battery import Battery
from batsim.calibration.batteries import calibrate_battery_fleet
from batsim.calibration.interconnector import calibrate_interconnector
from batsim.calibration.thermal import ThermalSupply, calibrate_thermal_supply
from batsim.config import SimConfig
from batsim.market.offers import InterconnectorLink


@dataclasses.dataclass(frozen=True)
class CalibratedMarket:
    """Market components calibrated once and shared by all replications.

    Attributes
    ----------
    thermal : ThermalSupply
        Must-run output and offer stack of the thermal fleet.
    interconnector : InterconnectorLink
        Limits and price margins of the link to the neighbour.
    batteries : tuple of Battery
        Battery fleet, one aggregate battery per duration group.
    """

    thermal: ThermalSupply
    interconnector: InterconnectorLink
    batteries: tuple[Battery, ...]


def calibrate_market(
    config: SimConfig, hourly: pd.DataFrame, units: pd.DataFrame
) -> CalibratedMarket:
    """Calibrate the market components to the processed hourly data.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    hourly : pandas.DataFrame
        Processed hourly inputs indexed by hour start.
    units : pandas.DataFrame
        Processed list of units.

    Returns
    -------
    CalibratedMarket
    """
    return CalibratedMarket(
        thermal=calibrate_thermal_supply(
            hourly, config.data, config.thermal_supply
        ),
        interconnector=calibrate_interconnector(
            hourly, config.data, config.interconnector
        ),
        batteries=calibrate_battery_fleet(units, config.battery_fleet),
    )
