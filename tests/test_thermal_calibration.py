import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.supply_curve import CUBIC, PIECEWISE_LINEAR
from batsim.calibration.thermal import (
    ThermalSupply,
    calibrate_thermal_supply,
    steepened,
    thermal_price_shocks,
)
from batsim.config import DataConfig, SimConfig, ThermalSupplyConfig
from batsim.market.offers import ThermalBlock


@pytest.fixture
def data(config: SimConfig) -> DataConfig:
    return dataclasses.replace(
        config.data,
        period_start="2025-01-01",
        period_end="2025-01-31",
    )


@pytest.fixture
def hourly_line() -> pd.DataFrame:
    """Thirty days in which price = 0.1 * thermal net load + 20."""
    hours = pd.date_range(
        "2025-01-01", "2025-01-31", freq="h", inclusive="left"
    )
    rng = np.random.default_rng(3)
    thermal = rng.uniform(100.0, 1500.0, len(hours))
    return pd.DataFrame(
        {
            "demand_mw": thermal + 500.0,
            "wind_available_mw": 400.0,
            "solar_available_mw": 100.0,
            "net_interchange_mw": 0.0,
            "battery_charge_mw": 0.0,
            "battery_discharge_mw": 0.0,
            "thermal_dispatch_mw": thermal,
            "price_aud_per_mwh": 0.1 * thermal + 20.0,
        },
        index=hours,
    )


def _supply(form: str = PIECEWISE_LINEAR) -> ThermalSupplyConfig:
    return ThermalSupplyConfig(
        curve_form=form,
        curve_segments=5,
        must_run_quantile=0.01,
        capacity_mw=2000.0,
        offer_steps=10,
    )


def test_stack_runs_from_must_run_to_capacity(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    supply = calibrate_thermal_supply(hourly_line, data, _supply())
    assert supply.must_run_mw == pytest.approx(
        hourly_line["thermal_dispatch_mw"].quantile(0.01)
    )
    capacities = [block.capacity_mw for block in supply.blocks]
    assert supply.must_run_mw + sum(capacities) == pytest.approx(2000.0)


def test_stack_follows_the_fitted_line(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    supply = calibrate_thermal_supply(hourly_line, data, _supply())
    quantity = supply.must_run_mw
    for block in supply.blocks:
        assert block.price_start_aud_per_mwh == pytest.approx(
            0.1 * quantity + 20.0, abs=1e-6
        )
        quantity += block.capacity_mw
        assert block.price_end_aud_per_mwh == pytest.approx(
            0.1 * quantity + 20.0, abs=1e-6
        )


def test_line_continues_above_observed_load(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    supply = calibrate_thermal_supply(hourly_line, data, _supply())
    top = supply.blocks[-1]
    assert top.price_end_aud_per_mwh == pytest.approx(0.1 * 2000.0 + 20.0)


def test_every_form_gives_a_rising_stack(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    supply = calibrate_thermal_supply(hourly_line, data, _supply(CUBIC))
    ends = [block.price_end_aud_per_mwh for block in supply.blocks]
    assert np.all(np.diff(ends) >= 0)


def test_must_run_above_capacity_is_rejected(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    supply = dataclasses.replace(_supply(), capacity_mw=50.0)
    with pytest.raises(ValueError, match="must-run"):
        calibrate_thermal_supply(hourly_line, data, supply)


def test_calibrated_market_can_be_saved_as_json(
    market: CalibratedMarket,
) -> None:
    saved = json.loads(json.dumps(dataclasses.asdict(market)))
    assert saved["thermal"]["must_run_mw"] == market.thermal.must_run_mw
    assert len(saved["thermal"]["blocks"]) == len(market.thermal.blocks)


def test_price_shocks_are_what_the_curve_misses(
    hourly_line: pd.DataFrame, data: DataConfig
) -> None:
    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 30.0, len(hourly_line))
    noisy = hourly_line.assign(
        price_aud_per_mwh=hourly_line["price_aud_per_mwh"] + noise
    )
    shocks = thermal_price_shocks(noisy, data, _supply())
    # The fitted line is close to the true one, so the shocks are
    # close to the noise added to the prices.
    assert np.corrcoef(shocks.to_numpy(), noise)[0, 1] > 0.99
    assert abs(shocks.mean()) < 1e-6


def test_steepening_rotates_around_the_pivot_price() -> None:
    supply = ThermalSupply(
        must_run_mw=50.0,
        blocks=(
            ThermalBlock("thermal_1", 100.0, 20.0, 60.0),
            ThermalBlock("thermal_2", 100.0, 60.0, 100.0),
        ),
    )
    # The pivot output 150 MW is the end of the first block (60).
    steep = steepened(supply, 1.5, 150.0, -1000.0)
    first, second = steep.blocks
    assert first.price_start_aud_per_mwh == pytest.approx(0.0)
    assert first.price_end_aud_per_mwh == pytest.approx(60.0)
    assert second.price_end_aud_per_mwh == pytest.approx(120.0)
    assert first.capacity_mw == 100.0
    floored = steepened(supply, 10.0, 150.0, -100.0)
    assert floored.blocks[0].price_start_aud_per_mwh == -100.0
