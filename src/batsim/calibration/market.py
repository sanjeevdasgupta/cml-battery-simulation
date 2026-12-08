"""Market components calibrated to historical data."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from batsim.calibration.thermal import ThermalSupply, calibrate_thermal_supply
from batsim.config import SimConfig
from batsim.data.prepare import read_hourly_inputs


@dataclasses.dataclass(frozen=True)
class CalibratedMarket:
    """Market components calibrated once and shared by all replications.

    Attributes
    ----------
    thermal : ThermalSupply
        Must-run output and offer stack of the thermal fleet.
    """

    thermal: ThermalSupply


def calibrate_market(
    config: SimConfig, project_root: Path
) -> CalibratedMarket:
    """Calibrate the market components to the processed hourly data.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    project_root : Path
        Project folder; data paths in ``config`` are relative to it.

    Returns
    -------
    CalibratedMarket
    """
    hourly = read_hourly_inputs(config.data, project_root)
    return CalibratedMarket(
        thermal=calibrate_thermal_supply(
            hourly, config.data, config.thermal_supply
        )
    )
