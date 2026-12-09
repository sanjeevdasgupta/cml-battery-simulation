import dataclasses

import pandas as pd
import pytest

from batsim.agents.battery import Battery
from batsim.calibration.batteries import calibrate_battery_fleet, fleet_units
from batsim.calibration.market import CalibratedMarket
from batsim.config import BatteryFleetConfig, SimConfig


@pytest.fixture
def fleet(config: SimConfig) -> BatteryFleetConfig:
    return config.battery_fleet


@pytest.fixture
def toy_units() -> pd.DataFrame:
    """Four batteries: three operating in July 2026, one not yet."""
    return pd.DataFrame(
        {
            "DUID": ["ONE_H", "TWO_H", "FOUR_H", "LATE"],
            "category": "battery",
            "DISPATCHTYPE": "BIDIRECTIONAL",
            "capacity_mw": [100.0, 50.0, 25.0, 80.0],
            "storage_mwh": [100.0, 100.0, 100.0, 160.0],
            "first_dispatch": pd.to_datetime(
                ["2024-08-01", "2025-01-01", "2026-07-20", "2026-08-05"]
            ),
            "last_dispatch": pd.to_datetime(
                ["2026-07-31", "2026-07-31", "2026-07-30", "2026-08-10"]
            ),
        }
    )


def test_fleet_is_units_dispatching_in_the_month(
    toy_units: pd.DataFrame,
) -> None:
    selected = fleet_units(toy_units, "2026-07")
    assert list(selected["DUID"]) == ["ONE_H", "TWO_H", "FOUR_H"]


def test_units_grouped_by_duration(
    toy_units: pd.DataFrame, fleet: BatteryFleetConfig
) -> None:
    batteries = calibrate_battery_fleet(toy_units, fleet)
    assert [b.name for b in batteries] == [
        "batteries_up_to_1.5h",
        "batteries_1.5_to_3h",
        "batteries_over_3h",
    ]
    assert [b.power_mw for b in batteries] == [100.0, 50.0, 25.0]
    assert [b.duration_hours for b in batteries] == [1.0, 2.0, 4.0]


def test_fleet_scale_multiplies_power_and_energy(
    toy_units: pd.DataFrame, fleet: BatteryFleetConfig
) -> None:
    half = calibrate_battery_fleet(
        toy_units, dataclasses.replace(fleet, fleet_scale=0.5)
    )
    assert half[0].power_mw == 50.0
    assert half[0].energy_mwh == 50.0


def test_missing_capacity_is_rejected(
    toy_units: pd.DataFrame, fleet: BatteryFleetConfig
) -> None:
    toy_units.loc[0, "storage_mwh"] = float("nan")
    with pytest.raises(ValueError, match="ONE_H"):
        calibrate_battery_fleet(toy_units, fleet)


def test_battery_derived_quantities() -> None:
    battery = Battery("b", 300.0, 600.0, 0.85, 0.05, 0.95, 0.5, 10.0, 0.1)
    assert battery.duration_hours == 2.0
    assert battery.one_way_efficiency == pytest.approx(0.85**0.5)
    assert battery.quadratic_degradation_aud_per_mw2h == pytest.approx(
        0.1 * 10.0 / 300.0
    )


def test_real_fleet_matches_july_2026(market: CalibratedMarket) -> None:
    power = sum(battery.power_mw for battery in market.batteries)
    energy = sum(battery.energy_mwh for battery in market.batteries)
    assert power == pytest.approx(1260.29)
    assert energy == pytest.approx(2358.2)
