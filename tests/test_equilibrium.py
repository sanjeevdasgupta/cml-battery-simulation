import dataclasses

import numpy as np
import pytest

from batsim.agents.battery import Battery
from batsim.agents.equilibrium import ReserveMarket, equilibrium_schedules
from batsim.config import BatteryOptimiserConfig, SimConfig
from batsim.market.offers import PriceSteps, battery_steps, combine
from batsim.market.period import clear_hours

FLOOR, CAP = -1000.0, 20300.0
FLEET = Battery("fleet", 1260.0, 2400.0, 0.85, 0.0, 1.0, 0.0, 10.0, 0.0)


def _stack(renewables_mw: float) -> PriceSteps:
    """Renewables at -30, then twenty 100 MW thermal steps from 60 up."""
    prices = np.r_[-30.0, 60.0 + 15.0 * np.arange(20)]
    quantities = np.r_[renewables_mw, np.full(20, 100.0)]
    return PriceSteps(prices, quantities, np.full(21, "other"))


@pytest.fixture
def settings(config: SimConfig) -> BatteryOptimiserConfig:
    return dataclasses.replace(
        config.battery_optimiser,
        degradation_segments=1,
        tie_break_aud_per_mwh=0,
    )


def _solve(settings: BatteryOptimiserConfig):
    return equilibrium_schedules(
        [FLEET],
        np.array([1000.0, 1600.0]),
        0.0,
        [_stack(1400.0), _stack(300.0)],
        [PriceSteps.empty(), PriceSteps.empty()],
        FLOOR,
        np.full(2, CAP),
        settings,
    )


def test_two_hour_example(settings: BatteryOptimiserConfig) -> None:
    # Without batteries the prices are -30 and 240. In equilibrium the
    # fleet charges 800 MW at midday and discharges 680 MW (= 800 *
    # 0.85) in the evening, until charging one more MWh costs exactly
    # what 0.85 MWh is worth in the evening net of degradation.
    plan = _solve(settings)
    schedule = plan.schedules[0]
    np.testing.assert_allclose(schedule.charge_mw, [800.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(schedule.discharge_mw, [0.0, 680.0], atol=1e-6)
    midday, evening = plan.prices_aud_per_mwh
    assert evening == pytest.approx(150.0)
    assert midday == pytest.approx(0.85 * (evening - 10.0))
    assert schedule.profit_aud > 0


def test_clearing_the_plan_gives_consistent_prices(
    settings: BatteryOptimiserConfig,
) -> None:
    # Re-clearing with the planned quantities gives the same evening
    # price; at midday the plan exactly uses up the 105 step, so any
    # price from 105 to 120 clears and the clearing reports 105.
    plan = _solve(settings)
    schedule = plan.schedules[0]
    offers, bids = [], []
    for hour, renewables in enumerate((1400.0, 300.0)):
        battery_offers, battery_bids = battery_steps(
            ["fleet"],
            schedule.charge_mw[hour : hour + 1],
            schedule.discharge_mw[hour : hour + 1],
            FLOOR,
            CAP,
        )
        offers.append(combine([_stack(renewables), battery_offers]))
        bids.append(battery_bids)
    cleared = clear_hours(
        np.array([1000.0, 1600.0]), 0.0, offers, bids, FLOOR, np.full(2, CAP)
    )
    assert cleared.price_aud_per_mwh[1] == pytest.approx(150.0)
    assert 105.0 <= cleared.price_aud_per_mwh[0] <= 120.0


def test_without_batteries_prices_follow_the_merit_order(
    settings: BatteryOptimiserConfig,
) -> None:
    plan = equilibrium_schedules(
        [],
        np.array([1000.0, 1600.0]),
        0.0,
        [_stack(1400.0), _stack(300.0)],
        [PriceSteps.empty(), PriceSteps.empty()],
        FLOOR,
        np.full(2, CAP),
        settings,
    )
    np.testing.assert_allclose(plan.prices_aud_per_mwh, [-30.0, 240.0])


def test_state_of_charge_stays_within_limits(
    settings: BatteryOptimiserConfig,
) -> None:
    schedule = _solve(settings).schedules[0]
    assert np.all(schedule.soc_mwh >= -1e-6)
    assert np.all(schedule.soc_mwh <= FLEET.energy_mwh + 1e-6)
    assert schedule.soc_mwh[-1] >= schedule.soc_mwh[0] - 1e-6


def test_reserves_take_power_and_energy_headroom(
    settings: BatteryOptimiserConfig,
) -> None:
    reserves = ReserveMarket(
        raise_price_aud_per_mw_h=np.array([0.0, 1000.0]),
        lower_price_aud_per_mw_h=np.array([0.0, 0.0]),
        raise_limit_mw=np.array([0.0, 1000.0]),
        lower_limit_mw=np.array([0.0, 0.0]),
        raise_delivery_share=np.array([0.2, 0.2]),
        lower_delivery_share=np.array([0.0, 0.0]),
        backing_hours=0.5,
    )
    plan = equilibrium_schedules(
        [FLEET],
        np.array([1000.0, 1600.0]),
        0.0,
        [_stack(1400.0), _stack(300.0)],
        [PriceSteps.empty(), PriceSteps.empty()],
        FLOOR,
        np.full(2, CAP),
        settings,
        reserves,
    )
    schedule = plan.schedules[0]
    np.testing.assert_allclose(schedule.raise_mw, [0.0, 1000.0], atol=1e-6)
    assert schedule.discharge_mw[1] <= FLEET.power_mw - 1000.0 + 1e-6
    assert schedule.soc_mwh[2] >= 0.5 * 1000.0 - 1e-6
    # Regulation draws its delivered energy from the state of charge.
    efficiency = FLEET.one_way_efficiency
    change = (
        efficiency * schedule.charge_mw
        - schedule.discharge_mw / efficiency
        - 0.2 * schedule.raise_mw / efficiency
    )
    np.testing.assert_allclose(np.diff(schedule.soc_mwh), change, atol=1e-6)
