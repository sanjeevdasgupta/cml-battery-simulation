import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.estimators.switchback import SwitchbackEstimator
from batsim.inputs.days import InputDays
from batsim.outcomes import MEAN_PRICE, MarketPath
from batsim.seeds import SeedBundle
from batsim.simulation.run import run_simulation
from batsim.simulation.switchback import run_switchback, switchback_assignment


@pytest.fixture(scope="module")
def config(config: SimConfig) -> SimConfig:
    """The base configuration with two-week periods."""
    return dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=14)
    )


def test_assignment_is_constant_within_blocks(config: SimConfig) -> None:
    design = config.estimators.switchback
    available = switchback_assignment(
        24 * 30, design, np.random.default_rng(3)
    )
    blocks = available.reshape(-1, design.block_hours)
    assert np.all(blocks == blocks[:, :1])
    assert 0 < blocks[:, 0].sum() < len(blocks)


def test_fleet_is_idle_in_off_blocks_and_inputs_match(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    switchback = run_switchback(config, market, days, seed=81)
    factual = run_simulation(config, market, days, SeedBundle.from_seed(81))
    off = ~switchback.fleet_available
    assert off.any() and switchback.fleet_available.any()
    assert np.all(switchback.battery_charge_mw[off] < 1e-6)
    assert np.all(switchback.battery_discharge_mw[off] < 1e-6)
    np.testing.assert_array_equal(
        switchback.inputs.demand_mw, factual.inputs.demand_mw
    )
    assert factual.fleet_available.all()


def _price_path(price: np.ndarray) -> MarketPath:
    """A market path that only varies in its price."""
    zeros = np.zeros(price.size)
    return MarketPath(
        np.datetime64("2025-01-01T00", "h") + np.arange(price.size),
        price,
        zeros,
        zeros,
        zeros,
        zeros,
    )


def test_block_contrast_recovers_a_constant_effect() -> None:
    estimator = SwitchbackEstimator(24, 0, 0.95, 50, 1)
    on = np.repeat([True, False, True, False, True, False], 24)
    rng = np.random.default_rng(5)
    price = rng.normal(50.0, 1.0, on.size) + 7.0 * on
    effects = estimator.block_contrast(_price_path(price), on)
    assert effects[MEAN_PRICE] == pytest.approx(7.0, abs=0.5)


def test_burn_in_leaves_the_same_hours_of_every_block_out() -> None:
    estimator = SwitchbackEstimator(24, 6, 0.95, 50, 1)
    on = np.repeat([True, False, True, False], 24)
    hour = np.arange(on.size) % 24
    # The fleet only matters in the first six hours of the day.
    price = np.where(on & (hour < 6), 10.0, 0.0)
    effects = estimator.block_contrast(_price_path(price), on)
    assert effects[MEAN_PRICE] == pytest.approx(0.0)


def test_too_few_blocks_give_no_estimate() -> None:
    estimator = SwitchbackEstimator(24, 0, 0.95, 50, 1)
    on = np.repeat([True, False], 24)
    effects = estimator.block_contrast(_price_path(np.zeros(48)), on)
    assert np.isnan(effects[MEAN_PRICE])
