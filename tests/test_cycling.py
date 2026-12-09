import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.cycling import (
    observed_cycles_per_day,
    simulated_cycles_per_day,
    with_cycling_cost,
)
from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.inputs.days import InputDays


def test_observed_cycles_use_the_fleet_operating_each_day() -> None:
    hours = pd.date_range("2025-08-01", periods=48, freq="h")
    hourly = pd.DataFrame(
        {"battery_discharge_mw": np.r_[np.full(24, 5.0), np.full(24, 10.0)]},
        index=hours,
    )
    units = pd.DataFrame(
        {
            "DUID": ["A", "B"],
            "category": "battery",
            "DISPATCHTYPE": "BIDIRECTIONAL",
            "storage_mwh": [120.0, 120.0],
            # B starts operating on the second day.
            "first_dispatch": pd.to_datetime(["2025-07-01", "2025-08-02"]),
            "last_dispatch": pd.to_datetime(["2025-09-01", "2025-09-01"]),
        }
    )
    # Day 1: 120 MWh over 120 MWh; day 2: 240 MWh over 240 MWh.
    cycles = observed_cycles_per_day(hourly, units, "2025-08-01", "2025-08-03")
    assert cycles == pytest.approx(1.0)


def test_cycling_cost_replaced_for_every_battery(
    market: CalibratedMarket,
) -> None:
    costly = with_cycling_cost(market, 50.0)
    assert {b.degradation_cost_aud_per_mwh for b in costly.batteries} == {50.0}
    assert costly.thermal == market.thermal


def test_higher_cost_means_less_cycling(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    short = dataclasses.replace(
        config,
        simulation=dataclasses.replace(config.simulation, n_days=7),
        cycling_calibration=dataclasses.replace(
            config.cycling_calibration, n_periods=1
        ),
    )
    cheap = simulated_cycles_per_day(
        short, with_cycling_cost(market, 5.0), days
    )
    costly = simulated_cycles_per_day(
        short, with_cycling_cost(market, 150.0), days
    )
    assert costly < cheap
