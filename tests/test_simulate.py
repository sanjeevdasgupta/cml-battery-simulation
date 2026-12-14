import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.offer_response import forecast_residual_demand_mw
from batsim.config import SimConfig
from batsim.inputs.days import InputDays
from batsim.market.offers import without_owners
from batsim.seeds import SeedBundle
from batsim.simulation.counterfactuals import (
    long_run_counterfactual,
    short_run_counterfactual,
)
from batsim.simulation.run import SimResult, plan_batteries, run_simulation

TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def config(config: SimConfig) -> SimConfig:
    """The base configuration with one-week periods, to keep tests fast."""
    return dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=7)
    )


@pytest.fixture(scope="module")
def factual(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> SimResult:
    return run_simulation(config, market, days, SeedBundle.from_seed(11))


@pytest.fixture(scope="module")
def counterfactual(factual: SimResult, config: SimConfig) -> SimResult:
    return short_run_counterfactual(factual, config)


def _check_energy_balance(result: SimResult) -> None:
    supply = (
        result.thermal_dispatch_mw
        + result.wind_dispatch_mw
        + result.solar_dispatch_mw
        + result.battery_discharge_mw.sum(axis=1)
        + result.import_mw
    )
    use = (
        result.inputs.demand_mw
        + result.rooftop_spill_mw
        - result.unserved_demand_mw
        + result.battery_charge_mw.sum(axis=1)
        + result.export_mw
    )
    np.testing.assert_allclose(supply, use, atol=1e-6)


def test_energy_balance_holds_every_hour(
    factual: SimResult, counterfactual: SimResult
) -> None:
    _check_energy_balance(factual)
    _check_energy_balance(counterfactual)


def test_curtailment_within_available_output(factual: SimResult) -> None:
    available = (
        factual.inputs.wind_available_mw + factual.inputs.solar_available_mw
    )
    assert np.all(factual.curtailment_mw >= -TOLERANCE)
    assert np.all(factual.curtailment_mw <= available + TOLERANCE)


def test_batteries_dispatched_as_planned_unless_at_price_limit(
    factual: SimResult, config: SimConfig
) -> None:
    price = factual.price_aud_per_mwh
    at_floor = price <= config.market.price_floor_aud_per_mwh + TOLERANCE
    at_cap = price >= factual.price_cap_aud_per_mwh - TOLERANCE
    plan = factual.battery_plan
    np.testing.assert_allclose(
        factual.battery_discharge_mw[~at_floor],
        plan.discharge_mw[~at_floor],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        factual.battery_charge_mw[~at_cap], plan.charge_mw[~at_cap], atol=1e-6
    )
    assert np.all(factual.battery_discharge_mw <= plan.discharge_mw + 1e-6)
    assert np.all(factual.battery_charge_mw <= plan.charge_mw + 1e-6)


def test_batteries_actually_operate(factual: SimResult) -> None:
    assert factual.battery_charge_mw.sum() > 0
    assert factual.battery_discharge_mw.sum() > 0


def test_counterfactual_removes_only_the_batteries(
    factual: SimResult, counterfactual: SimResult
) -> None:
    batteries = factual.battery_plan.names
    assert counterfactual.battery_charge_mw.size == 0
    assert counterfactual.inputs is factual.inputs
    for with_batteries, without in zip(
        factual.offers, counterfactual.offers, strict=True
    ):
        assert not np.isin(without.owners, batteries).any()
        kept = ~np.isin(with_batteries.owners, batteries)
        np.testing.assert_array_equal(
            with_batteries.quantities_mw[kept], without.quantities_mw
        )
        np.testing.assert_array_equal(
            with_batteries.prices_aud_per_mwh[kept],
            without.prices_aud_per_mwh,
        )


def test_charging_raises_and_discharging_lowers_prices(
    factual: SimResult, counterfactual: SimResult
) -> None:
    # Extra demand can only move the price up along the offer stack,
    # extra supply only down.
    net = factual.fleet_net_discharge_mw
    change = factual.price_aud_per_mwh - counterfactual.price_aud_per_mwh
    assert np.all(change[net < -TOLERANCE] >= -TOLERANCE)
    assert np.all(change[net > TOLERANCE] <= TOLERANCE)
    assert np.all(np.abs(change[np.abs(net) <= TOLERANCE]) <= TOLERANCE)


def test_charging_reduces_curtailment(
    factual: SimResult, counterfactual: SimResult
) -> None:
    net = factual.fleet_net_discharge_mw
    charging = net < -TOLERANCE
    reduction = counterfactual.curtailment_mw - factual.curtailment_mw
    assert np.all(reduction[charging] >= -TOLERANCE)
    # Curtailment cannot fall by more than the energy the fleet absorbed.
    assert np.all(reduction[charging] <= -net[charging] + TOLERANCE)


def test_same_seed_gives_same_run(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    first = run_simulation(config, market, days, SeedBundle.from_seed(3))
    second = run_simulation(config, market, days, SeedBundle.from_seed(3))
    np.testing.assert_array_equal(
        first.price_aud_per_mwh, second.price_aud_per_mwh
    )
    np.testing.assert_array_equal(
        first.battery_charge_mw, second.battery_charge_mw
    )


def test_results_are_read_only(factual: SimResult) -> None:
    with pytest.raises(ValueError):
        factual.price_aud_per_mwh[0] = 0.0


def test_price_shocks_shift_thermal_offers(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    shocked = dataclasses.replace(
        config,
        price_shocks=dataclasses.replace(config.price_shocks, enabled=True),
    )
    plain = run_simulation(config, market, days, SeedBundle.from_seed(21))
    with_shocks = run_simulation(
        shocked, market, days, SeedBundle.from_seed(21)
    )
    hour = int(np.argmax(np.abs(plain.inputs.price_shock_aud_per_mwh)))
    shock = plain.inputs.price_shock_aud_per_mwh[hour]
    first = plain.offers[hour].owners == "thermal_2"
    before = plain.offers[hour].prices_aud_per_mwh[first][0]
    after = with_shocks.offers[hour].prices_aud_per_mwh[first][0]
    cap = plain.price_cap_aud_per_mwh[hour]
    assert after == pytest.approx(np.clip(before + shock, -1000.0, cap))


def test_forecasts_change_plans_but_not_actual_inputs(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    forecasting = dataclasses.replace(
        config,
        forecast_errors=dataclasses.replace(config.forecast_errors, scale=1.0),
    )
    exact = run_simulation(config, market, days, SeedBundle.from_seed(31))
    planned = run_simulation(
        forecasting, market, days, SeedBundle.from_seed(31)
    )
    np.testing.assert_array_equal(
        planned.inputs.demand_mw, exact.inputs.demand_mw
    )
    assert not np.allclose(
        planned.battery_discharge_mw, exact.battery_discharge_mw
    )
    _check_energy_balance(exact)


def test_thermal_offers_anticipate_the_battery_plan(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    responding = dataclasses.replace(
        config,
        offer_response=dataclasses.replace(
            config.offer_response, enabled=True
        ),
    )
    factual = run_simulation(
        responding, market, days, SeedBundle.from_seed(41)
    )
    plan = factual.battery_plan
    planned_net = plan.discharge_mw.sum(axis=1) - plan.charge_mw.sum(axis=1)
    expected = market.offer_response.shift_mw(
        forecast_residual_demand_mw(factual.inputs) - planned_net
    )
    np.testing.assert_array_equal(factual.thermal.shift_mw, expected)
    _check_energy_balance(factual)
    short = short_run_counterfactual(factual, responding)
    long = long_run_counterfactual(factual, responding, market)
    assert not np.allclose(long.price_aud_per_mwh, short.price_aud_per_mwh)
    np.testing.assert_array_equal(
        long.thermal.outage_share, factual.thermal.outage_share
    )


def test_reserves_stay_within_limits_and_regulation_is_dispatched(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    with_reserves = dataclasses.replace(
        config, reserves=dataclasses.replace(config.reserves, enabled=True)
    )
    result = run_simulation(
        with_reserves, market, days, SeedBundle.from_seed(51)
    )
    plan = result.battery_plan
    inputs = result.inputs
    assert plan.raise_mw.sum() > 0
    assert np.all(plan.raise_mw.sum(axis=1) <= inputs.raise_limit_mw + 1e-6)
    assert np.all(plan.lower_mw.sum(axis=1) <= inputs.lower_limit_mw + 1e-6)
    power = np.array([battery.power_mw for battery in plan.batteries])
    assert np.all(plan.discharge_mw + plan.raise_mw <= power + 1e-6)
    assert np.all(plan.charge_mw + plan.lower_mw <= power + 1e-6)
    np.testing.assert_allclose(
        plan.regulation_discharge_mw,
        with_reserves.reserves.raise_deployment_share
        * inputs.raise_regulation_share[:, None]
        * plan.raise_mw,
    )
    _check_energy_balance(result)


def test_rolling_plan_carries_the_state_of_charge(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    result = run_simulation(config, market, days, SeedBundle.from_seed(61))
    inputs = result.inputs
    offers = [
        without_owners(stack, result.battery_plan.names)
        for stack in result.offers
    ]
    bids = [
        without_owners(stack, result.battery_plan.names)
        for stack in result.bids
    ]
    schedules = plan_batteries(config, market, inputs, offers, bids)
    for battery, schedule in zip(market.batteries, schedules, strict=True):
        efficiency = battery.one_way_efficiency
        change = (
            efficiency * schedule.charge_mw
            - schedule.discharge_mw / efficiency
        )
        np.testing.assert_allclose(
            np.diff(schedule.soc_mwh), change, atol=1e-6
        )
        assert len(schedule.charge_mw) == inputs.n_hours
    # Planning the whole week at once may differ, but not by much.
    whole = dataclasses.replace(
        config,
        battery_optimiser=dataclasses.replace(
            config.battery_optimiser,
            horizon_hours=inputs.n_hours,
            commit_hours=inputs.n_hours,
        ),
    )
    full = plan_batteries(whole, market, inputs, offers, bids)
    rolling = sum(s.discharge_mw.sum() for s in schedules)
    assert rolling == pytest.approx(
        sum(s.discharge_mw.sum() for s in full), rel=0.2
    )


def test_plan_without_one_battery_keeps_the_others(
    factual: SimResult,
) -> None:
    plan = factual.battery_plan
    removed = plan.names[0]
    rest = plan.without(removed)
    assert rest.names == plan.names[1:]
    np.testing.assert_array_equal(rest.charge_mw, plan.charge_mw[:, 1:])
    with pytest.raises(ValueError, match="no battery"):
        plan.without("missing")
