"""Market components calibrated to historical data."""

from __future__ import annotations

import dataclasses

import pandas as pd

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
    """

    thermal: ThermalSupply
    interconnector: InterconnectorLink


def calibrate_market(
    config: SimConfig, hourly: pd.DataFrame
) -> CalibratedMarket:
    """Calibrate the market components to the processed hourly data.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    hourly : pandas.DataFrame
        Processed hourly inputs indexed by hour start.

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
    )
