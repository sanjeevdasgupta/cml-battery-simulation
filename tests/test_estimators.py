import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import short_run_counterfactual
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.estimators.naive import NaiveRegression
from batsim.inputs.days import InputDays
from batsim.market.offers import PriceSteps
from batsim.observe import AnalystData, observe
from batsim.outcomes import MEAN_PRICE, OUTCOMES, hourly_outcome
from batsim.seeds import SeedBundle
from batsim.simulate import run_simulation

FLOOR = -1000.0
CAP = 17500.0


@pytest.fixture(scope="module")
def config(config: SimConfig) -> SimConfig:
    """The base configuration with one-week periods, to keep tests fast."""
    return dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=7)
    )


def _steps(
    prices: list[float], quantities: list[float], owners: list[str]
) -> PriceSteps:
    return PriceSteps(np.array(prices), np.array(quantities), np.array(owners))


def _toy_data(
    price: np.ndarray,
    net_discharge: np.ndarray,
    residual_demand: np.ndarray,
    offers: tuple[PriceSteps, ...] | None = None,
    bids: tuple[PriceSteps, ...] | None = None,
    demand: np.ndarray | None = None,
) -> AnalystData:
    """Observed data for a hand-made market with one battery."""
    n = len(price)
    zeros = np.zeros(n)
    empty = tuple(PriceSteps.empty() for _ in range(n))
    return AnalystData(
        timestamps=np.datetime64("2025-01-01T00", "h") + np.arange(n),
        price_aud_per_mwh=price,
        price_floor_aud_per_mwh=FLOOR,
        price_cap_aud_per_mwh=np.full(n, CAP),
        demand_mw=residual_demand if demand is None else demand,
        neighbour_price_aud_per_mwh=zeros,
        import_mw=zeros,
        export_mw=zeros,
        wind_available_mw=zeros,
        solar_available_mw=zeros,
        wind_dispatch_mw=zeros,
        solar_dispatch_mw=zeros,
        thermal_dispatch_mw=zeros,
        must_run_mw=0.0,
        battery_names=("battery",),
        battery_power_mw=np.array([100.0]),
        battery_energy_mwh=np.array([200.0]),
        battery_charge_mw=np.maximum(-net_discharge, 0.0)[:, np.newaxis],
        battery_discharge_mw=np.maximum(net_discharge, 0.0)[:, np.newaxis],
        offers=empty if offers is None else offers,
        bids=empty if bids is None else bids,
    )


def test_naive_regression_recovers_a_linear_effect() -> None:
    # Toy process where the regression is correctly specified: net
    # discharge is random, independent of everything else, and lowers
    # the price by 0.3 AUD/MWh per MW.
    rng = np.random.default_rng(0)
    n = 5000
    net = rng.normal(-5.0, 100.0, n)
    residual_demand = rng.uniform(500.0, 1500.0, n)
    price = 20.0 + 0.05 * residual_demand - 0.3 * net + rng.normal(0, 5, n)
    data = _toy_data(price, net, residual_demand)
    result = NaiveRegression(hac_max_lags=24, confidence_level=0.95).estimate(
        data, MEAN_PRICE
    )
    true_effect = -0.3 * net.mean()
    assert result.ci_low <= true_effect <= result.ci_high
    assert result.estimate == pytest.approx(true_effect, abs=0.1)
    assert result.std_error > 0


def test_bid_based_on_hand_example() -> None:
    # One hour: offers of 100 MW at 10 and 100 MW at 50 AUD/MWh,
    # demand 80 MW, and a battery charging 60 MW. With the battery the
    # 50 AUD/MWh offer sets the price; without it, the 10 AUD/MWh one.
    offers = (
        _steps([10.0, 50.0], [100.0, 100.0], ["thermal_a", "thermal_b"]),
    )
    bids = (_steps([CAP], [60.0], ["battery"]),)
    data = _toy_data(
        price=np.array([50.0]),
        net_discharge=np.array([-60.0]),
        residual_demand=np.array([80.0]),
        offers=offers,
        bids=bids,
    )
    result = BidBasedCounterfactual().estimate(data, MEAN_PRICE)
    assert result.estimate == pytest.approx(40.0)
    assert result.std_error == 0.0


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_bid_based_matches_true_short_run_effect(
    config: SimConfig, market: CalibratedMarket, days: InputDays, outcome: str
) -> None:
    # With fixed offers, re-clearing the observed bids reproduces the
    # simulation's own counterfactual exactly.
    factual = run_simulation(config, market, days, SeedBundle.from_seed(8))
    counterfactual = short_run_counterfactual(factual, config)
    truth = float(
        (
            hourly_outcome(
                outcome, factual.price_aud_per_mwh, factual.curtailment_mw
            )
            - hourly_outcome(
                outcome,
                counterfactual.price_aud_per_mwh,
                counterfactual.curtailment_mw,
            )
        ).mean()
    )
    result = BidBasedCounterfactual().estimate(
        observe(factual, config), outcome
    )
    assert result.estimate == pytest.approx(truth, abs=1e-9)


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_naive_regression_runs_on_simulated_data(
    config: SimConfig, market: CalibratedMarket, days: InputDays, outcome: str
) -> None:
    data = observe(
        run_simulation(config, market, days, SeedBundle.from_seed(8)), config
    )
    settings = config.estimators
    result = NaiveRegression(
        settings.naive_regression.hac_max_lags, settings.confidence_level
    ).estimate(data, outcome)
    assert np.isfinite(result.estimate)
    assert result.ci_low <= result.estimate <= result.ci_high
