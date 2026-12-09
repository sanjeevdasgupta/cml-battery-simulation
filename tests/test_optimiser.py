import dataclasses

import numpy as np
import pytest

from batsim.agents.battery import Battery
from batsim.agents.optimiser import BatterySchedule, optimise_schedule
from batsim.calibration.market import CalibratedMarket
from batsim.config import BatteryOptimiserConfig, SimConfig

TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def battery(market: CalibratedMarket) -> Battery:
    """The fleet's medium-duration battery (about two hours)."""
    return market.batteries[1]


@pytest.fixture(scope="module")
def settings(config: SimConfig) -> BatteryOptimiserConfig:
    return config.battery_optimiser


def _daily_prices(n_days: int) -> np.ndarray:
    """Cheap at midday, expensive in the evening, moderate otherwise."""
    day = np.full(24, 60.0)
    day[10:15] = -40.0
    day[17:21] = 300.0
    return np.tile(day, n_days)


def _check_physics(battery: Battery, schedule: BatterySchedule) -> None:
    eff = battery.one_way_efficiency
    expected_soc = schedule.soc_mwh[:-1] + (
        eff * schedule.charge_mw - schedule.discharge_mw / eff
    )
    np.testing.assert_allclose(schedule.soc_mwh[1:], expected_soc, atol=1e-6)
    soc_min = battery.soc_min_share * battery.energy_mwh
    soc_max = battery.soc_max_share * battery.energy_mwh
    assert np.all(schedule.soc_mwh >= soc_min - TOLERANCE)
    assert np.all(schedule.soc_mwh <= soc_max + TOLERANCE)
    assert np.all(schedule.charge_mw <= battery.power_mw + TOLERANCE)
    assert np.all(schedule.discharge_mw <= battery.power_mw + TOLERANCE)
    start = battery.initial_soc_share * battery.energy_mwh
    assert schedule.soc_mwh[0] == pytest.approx(start)
    assert schedule.soc_mwh[-1] >= start - TOLERANCE


def test_charges_cheap_and_discharges_expensive(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    prices = _daily_prices(3)
    schedule = optimise_schedule(battery, prices, settings)
    _check_physics(battery, schedule)
    assert schedule.charge_mw[prices < 0].sum() > 0
    assert schedule.discharge_mw[prices > 200].sum() > 0
    assert schedule.discharge_mw[prices < 0].sum() == pytest.approx(0.0)
    assert schedule.profit_aud > 0


def test_never_charges_and_discharges_in_same_hour(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    # Floor-price hours make wasting energy through losses profitable
    # if charging and discharging could happen at once.
    prices = _daily_prices(3)
    prices[34:38] = -1000.0
    schedule = optimise_schedule(battery, prices, settings)
    _check_physics(battery, schedule)
    both = np.minimum(schedule.charge_mw, schedule.discharge_mw)
    assert np.all(both <= TOLERANCE)


def test_flat_prices_mean_no_cycling(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    schedule = optimise_schedule(battery, np.full(48, 80.0), settings)
    assert schedule.charge_mw.sum() == pytest.approx(0.0, abs=TOLERANCE)
    assert schedule.discharge_mw.sum() == pytest.approx(0.0, abs=TOLERANCE)


def test_profit_matches_prices_and_degradation(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    prices = _daily_prices(2)
    schedule = optimise_schedule(battery, prices, settings)
    revenue = prices @ schedule.net_discharge_mw
    linear = battery.degradation_cost_aud_per_mwh * schedule.discharge_mw
    # The segmented quadratic term lies between zero and its exact value
    # evaluated at full power for every MW discharged.
    quadratic_max = (
        0.5
        * battery.quadratic_degradation_aud_per_mw2h
        * battery.power_mw
        * schedule.discharge_mw
    )
    assert schedule.profit_aud <= revenue - linear.sum() + TOLERANCE
    assert schedule.profit_aud >= (
        revenue - linear.sum() - quadratic_max.sum() - TOLERANCE
    )


def test_schedule_is_unique_with_tied_prices(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    # Many exactly equal prices: without tie-breaking the battery would
    # be indifferent between these hours.
    prices = np.tile([20.0, 20.0, 20.0, 150.0, 150.0, 150.0], 8)
    first = optimise_schedule(battery, prices, settings)
    # A different path through the solver must give the same schedule.
    second = optimise_schedule(
        battery,
        prices,
        settings,
        solver_options={"presolve": "off", "random_seed": 12345},
    )
    np.testing.assert_allclose(first.charge_mw, second.charge_mw, atol=1e-6)
    np.testing.assert_allclose(
        first.discharge_mw, second.discharge_mw, atol=1e-6
    )


def test_end_state_of_charge_at_least_start(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    # Prices fall over the period, so emptying the battery at the start
    # would pay if it did not have to be refilled.
    prices = np.linspace(500.0, 0.0, 24)
    schedule = optimise_schedule(battery, prices, settings)
    _check_physics(battery, schedule)


def test_no_degradation_term_still_solves(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    linear_only = dataclasses.replace(
        battery, quadratic_degradation_factor=0.0
    )
    schedule = optimise_schedule(linear_only, _daily_prices(2), settings)
    _check_physics(linear_only, schedule)


def test_schedule_never_negative_over_many_price_paths(
    battery: Battery, settings: BatteryOptimiserConfig
) -> None:
    # Solver tolerances can produce values like -1e-12; the schedule
    # must still be non-negative so it can be submitted as offers.
    rng = np.random.default_rng(1)
    for _ in range(20):
        prices = rng.choice([-1000.0, -30.0, 45.0, 80.0, 300.0], size=72)
        schedule = optimise_schedule(battery, prices, settings)
        assert np.all(schedule.charge_mw >= 0.0)
        assert np.all(schedule.discharge_mw >= 0.0)
