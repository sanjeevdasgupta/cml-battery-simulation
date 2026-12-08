import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import short_run_counterfactual
from batsim.seeds import SeedBundle
from batsim.simulate import SimResult, run_simulation

TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def factual(config: SimConfig, market: CalibratedMarket) -> SimResult:
    return run_simulation(config, market, SeedBundle.from_seed(11))


@pytest.fixture(scope="module")
def counterfactual(factual: SimResult, config: SimConfig) -> SimResult:
    return short_run_counterfactual(factual, config)


def _check_energy_balance(result: SimResult) -> None:
    supply = (
        result.thermal_dispatch_mw
        + result.wind_dispatch_mw
        + result.solar_dispatch_mw
        + result.battery_discharge_mw.sum(axis=1)
    )
    use = (
        result.inputs.demand_mw
        - result.unserved_demand_mw
        + result.battery_charge_mw.sum(axis=1)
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


def test_batteries_dispatched_as_planned(factual: SimResult) -> None:
    np.testing.assert_allclose(
        factual.battery_charge_mw, factual.battery_plan.charge_mw, atol=1e-6
    )
    np.testing.assert_allclose(
        factual.battery_discharge_mw,
        factual.battery_plan.discharge_mw,
        atol=1e-6,
    )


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
    config: SimConfig, market: CalibratedMarket
) -> None:
    first = run_simulation(config, market, SeedBundle.from_seed(3))
    second = run_simulation(config, market, SeedBundle.from_seed(3))
    np.testing.assert_array_equal(
        first.price_aud_per_mwh, second.price_aud_per_mwh
    )
    np.testing.assert_array_equal(
        first.battery_charge_mw, second.battery_charge_mw
    )


def test_results_are_read_only(factual: SimResult) -> None:
    with pytest.raises(ValueError):
        factual.price_aud_per_mwh[0] = 0.0
