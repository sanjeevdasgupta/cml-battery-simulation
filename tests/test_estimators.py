import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.counterfactuals import short_run_counterfactual
from batsim.estimators.base import EstimateResult
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.estimators.fitting import segment_columns, spline_knots
from batsim.estimators.ml_counterfactual import (
    BoostingSettings,
    MLCounterfactual,
)
from batsim.estimators.naive import NaiveRegression, NaiveSettings
from batsim.estimators.supply_stack import SupplyStack, SupplyStackSettings
from batsim.estimators.switchback import SwitchbackEstimator
from batsim.evaluation.montecarlo import true_effects
from batsim.inputs.days import InputDays
from batsim.market.offers import PriceSteps
from batsim.observe import AnalystData, observe
from batsim.outcomes import MEAN_PRICE, OUTCOMES, SOLAR_CAPTURE_PRICE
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


FAST_NAIVE = NaiveSettings(
    bootstrap_replications=20, bootstrap_block_days=7, seed=1
)


def _by_outcome(results: list[EstimateResult]) -> dict[str, EstimateResult]:
    """Index an estimator's results by outcome."""
    assert [result.outcome for result in results] == list(OUTCOMES)
    return {result.outcome: result for result in results}


def _assert_valid(results: list[EstimateResult]) -> None:
    """Every outcome has a finite estimate inside its interval."""
    for result in _by_outcome(results).values():
        assert np.isfinite(result.estimate), result.outcome
        assert result.ci_low <= result.estimate <= result.ci_high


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
    fleet_available: np.ndarray | None = None,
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
        import_limit_mw=zeros,
        export_limit_mw=zeros,
        wind_available_mw=zeros,
        solar_available_mw=zeros,
        forecast_demand_mw=zeros,
        forecast_wind_available_mw=zeros,
        forecast_solar_available_mw=zeros,
        wind_dispatch_mw=zeros,
        solar_dispatch_mw=zeros,
        thermal_dispatch_mw=zeros,
        thermal_committed_mw=zeros,
        must_run_mw=0.0,
        fleet_available=np.ones(n, dtype=bool)
        if fleet_available is None
        else fleet_available,
        battery_names=("battery",),
        battery_power_mw=np.array([100.0]),
        battery_energy_mwh=np.array([200.0]),
        battery_charge_mw=np.maximum(-net_discharge, 0.0)[:, np.newaxis],
        battery_discharge_mw=np.maximum(net_discharge, 0.0)[:, np.newaxis],
        raise_price_aud_per_mw_h=zeros,
        lower_price_aud_per_mw_h=zeros,
        battery_raise_mw=zeros[:, np.newaxis],
        battery_lower_mw=zeros[:, np.newaxis],
        offers=empty if offers is None else offers,
        bids=empty if bids is None else bids,
    )


def test_naive_regression_recovers_a_linear_effect() -> None:
    # Toy process where the regression is correctly specified: net
    # discharge is random, independent of everything else, and lowers
    # the price by 0.3 AUD/MWh per MW.
    rng = np.random.default_rng(0)
    n = 24 * 200
    net = rng.normal(-5.0, 100.0, n)
    residual_demand = rng.uniform(500.0, 1500.0, n)
    price = 20.0 + 0.05 * residual_demand - 0.3 * net + rng.normal(0, 5, n)
    data = _toy_data(price, net, residual_demand)
    result = _by_outcome(NaiveRegression(FAST_NAIVE, 0.95).estimate(data))[
        MEAN_PRICE
    ]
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
    result = _by_outcome(BidBasedCounterfactual().estimate(data))[MEAN_PRICE]
    assert result.estimate == pytest.approx(40.0)
    assert result.std_error == 0.0


def test_bid_based_matches_true_short_run_effect(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    # With fixed offers, re-clearing the observed bids reproduces the
    # simulation's own counterfactual exactly, for every outcome.
    factual = run_simulation(config, market, days, SeedBundle.from_seed(8))
    truth = true_effects(factual, short_run_counterfactual(factual, config))
    results = _by_outcome(
        BidBasedCounterfactual().estimate(observe(factual, config))
    )
    for outcome in OUTCOMES:
        assert results[outcome].estimate == pytest.approx(
            truth[outcome], abs=1e-9
        )


def test_naive_regression_runs_on_simulated_data(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    data = observe(
        run_simulation(config, market, days, SeedBundle.from_seed(8)), config
    )
    _assert_valid(NaiveRegression(FAST_NAIVE, 0.95).estimate(data))


FAST_BOOSTING = BoostingSettings(
    n_estimators=100,
    learning_rate=0.1,
    num_leaves=15,
    min_child_samples=20,
    bootstrap_replications=5,
    bootstrap_block_days=7,
    seed=1,
    spline_knots=9,
    regime_min_days=7,
    spline_regime_min_days=7,
)


@pytest.mark.parametrize("model", ["trees", "spline"])
@pytest.mark.parametrize("control_function", [False, True])
def test_ml_counterfactual_recovers_an_exogenous_effect(
    control_function: bool, model: str
) -> None:
    # Battery load is random and independent of everything else, so
    # both variants should recover the effect of removing it from a
    # convex supply curve.
    rng = np.random.default_rng(2)
    n = 24 * 90
    net = rng.normal(0.0, 150.0, n)
    residual_demand = rng.uniform(200.0, 1600.0, n)

    def supply(load: np.ndarray) -> np.ndarray:
        return 10.0 + 0.02 * load + 5e-5 * load**2

    load = residual_demand - net
    price = supply(load) + rng.normal(0.0, 2.0, n)
    data = _toy_data(price, net, residual_demand)
    truth = float(np.mean(supply(load) - supply(residual_demand)))
    result = _by_outcome(
        MLCounterfactual(
            FAST_BOOSTING, 0.95, control_function=control_function, model=model
        ).estimate(data)
    )[MEAN_PRICE]
    assert result.estimate == pytest.approx(truth, abs=0.25 * abs(truth))
    assert result.std_error > 0
    # Load with batteries spreads wider than without, so the
    # counterfactual stays within the observed range.
    assert result.extrapolated_share == pytest.approx(0.0, abs=0.01)
    prefix = "ml" if model == "trees" else "spline"
    suffix = "control_function" if control_function else "counterfactual"
    assert result.estimator_id == f"{prefix}_{suffix}"


@pytest.mark.parametrize("model", ["trees", "spline"])
@pytest.mark.parametrize("control_function", [False, True])
def test_ml_counterfactual_runs_on_simulated_data(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    control_function: bool,
    model: str,
) -> None:
    data = observe(
        run_simulation(config, market, days, SeedBundle.from_seed(8)), config
    )
    _assert_valid(
        MLCounterfactual(
            FAST_BOOSTING, 0.95, control_function=control_function, model=model
        ).estimate(data)
    )


def test_switchback_compares_blocks_after_burn_in() -> None:
    # Fleet on in odd days. The price is 50 when the fleet is off and
    # 40 when on, except during the first 6 hours of each day, which
    # carry over the previous day's state.
    n_days = 20
    hour = np.arange(24 * n_days)
    on = (hour // 24) % 2 == 1
    price = np.where(on, 40.0, 50.0)
    price[hour % 24 < 6] = 1000.0
    data = _toy_data(
        price, np.zeros(len(hour)), np.zeros(len(hour)), fleet_available=on
    )
    estimator = SwitchbackEstimator(24, 6, 0.95, 50, 1)
    result = _by_outcome(estimator.estimate(data))[MEAN_PRICE]
    assert result.estimate == pytest.approx(-10.0)
    assert result.std_error == pytest.approx(0.0)
    with pytest.raises(ValueError, match="switchback"):
        estimator.estimate(
            _toy_data(price, np.zeros(len(hour)), np.zeros(len(hour)))
        )


def test_switchback_estimates_ratio_outcomes() -> None:
    # Solar output is 100 MW in even hours and 300 MW in odd ones; with
    # the fleet on, prices are 20 lower in the odd hours only, so the
    # solar capture price falls by 20 * 300 / 400 = 15.
    n_days = 20
    hour = np.arange(24 * n_days)
    on = (hour // 24) % 2 == 1
    odd = hour % 2 == 1
    price = np.where(on & odd, 30.0, 50.0)
    solar = np.where(odd, 300.0, 100.0)
    data = dataclasses.replace(
        _toy_data(
            price, np.zeros(len(hour)), np.zeros(len(hour)), fleet_available=on
        ),
        solar_available_mw=solar,
        solar_dispatch_mw=solar,
    )
    results = _by_outcome(
        SwitchbackEstimator(24, 0, 0.95, 50, 1).estimate(data)
    )
    assert results[SOLAR_CAPTURE_PRICE].estimate == pytest.approx(-15.0)
    assert results[MEAN_PRICE].estimate == pytest.approx(-10.0)


def test_spline_extrapolates_linearly_beyond_the_data() -> None:
    # Load runs from 0 to 1000 MW with a slope of 0.1; removing 200 MW
    # of charging at the top moves the counterfactual beyond the data.
    rng = np.random.default_rng(4)
    n = 24 * 30
    residual_demand = rng.uniform(0.0, 1000.0, n)
    net = np.where(residual_demand > 900.0, 200.0, 0.0)
    load = residual_demand - net
    price = 0.1 * load + 30.0
    data = _toy_data(price, net, residual_demand)
    trees = _by_outcome(
        MLCounterfactual(FAST_BOOSTING, 0.95, False).estimate(data)
    )[MEAN_PRICE]
    spline = _by_outcome(
        MLCounterfactual(FAST_BOOSTING, 0.95, False, model="spline").estimate(
            data
        )
    )[MEAN_PRICE]
    truth = float(np.mean(-0.1 * net))
    assert spline.estimate == pytest.approx(truth, rel=0.05)
    assert abs(trees.estimate) < abs(truth)


FAST_STACK = SupplyStackSettings(
    knots=9,
    window_days=7,
    window_knots=4,
    shock="price",
    bootstrap_replications=5,
    bootstrap_block_days=7,
    seed=1,
)


def test_supply_stack_recovers_a_known_market() -> None:
    # Thermal supply 100 + 2 * price, all wind and solar dispatched and
    # no trade: the price clears thermal supply against demand net of
    # battery operation, so removing the batteries moves it by half
    # their net discharge.
    rng = np.random.default_rng(5)
    n = 24 * 60
    net = rng.normal(0.0, 100.0, n)
    demand = rng.uniform(400.0, 1400.0, n)
    price = (demand - net - 100.0) / 2.0
    data = dataclasses.replace(
        _toy_data(price, net, demand, demand=demand),
        thermal_dispatch_mw=demand - net,
    )
    result = _by_outcome(SupplyStack(FAST_STACK, 0.95).estimate(data))[
        MEAN_PRICE
    ]
    truth = float(np.mean(-net / 2.0))
    assert result.estimate == pytest.approx(truth, abs=0.5)
    assert result.estimator_id == "supply_stack"


@pytest.mark.parametrize("shifter", [None, "commit"])
def test_supply_stack_runs_on_simulated_data(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    shifter: str | None,
) -> None:
    data = observe(
        run_simulation(config, market, days, SeedBundle.from_seed(8)), config
    )
    _assert_valid(SupplyStack(FAST_STACK, 0.95, shifter).estimate(data))


def test_supply_stack_scales_the_effect_with_battery_output() -> None:
    # Same linear market as above: halving the battery's output halves
    # its price effect, and removing it gives the fleet effect.
    rng = np.random.default_rng(5)
    n = 24 * 60
    net = rng.normal(0.0, 100.0, n)
    demand = rng.uniform(400.0, 1400.0, n)
    data = dataclasses.replace(
        _toy_data((demand - net - 100.0) / 2.0, net, demand, demand=demand),
        thermal_dispatch_mw=demand - net,
    )
    estimates = SupplyStack(FAST_STACK, 0.95).estimate_changes(
        data, {"half": {"battery": 0.5}, "removed": {"battery": 0.0}}
    )
    half = _by_outcome(estimates["half"])[MEAN_PRICE].estimate
    removed = _by_outcome(estimates["removed"])[MEAN_PRICE].estimate
    assert half == pytest.approx(removed / 2.0, rel=0.05)
    assert removed == pytest.approx(float(np.mean(-net / 2.0)), abs=0.5)


def test_commit_variant_separates_commitment_from_the_curve() -> None:
    # The price depends on spare committed capacity (Butters et al.'s
    # form): 30 + 0.05 * (output - committed). Committed capacity is
    # high when output is high, so the plain curve learned from output
    # alone is too flat; shifting it with committed capacity recovers
    # the effect of removing the batteries, which leaves commitment as
    # observed: 0.05 * mean net discharge.
    rng = np.random.default_rng(6)
    n = 24 * 60
    net = rng.normal(100.0, 50.0, n)
    demand = rng.uniform(400.0, 1400.0, n)
    output = demand - net
    committed = 0.8 * demand + rng.normal(0.0, 100.0, n)
    price = 30.0 + 0.05 * (output - committed)
    data = dataclasses.replace(
        _toy_data(price, net, demand, demand=demand),
        thermal_dispatch_mw=output,
        thermal_committed_mw=committed,
    )
    plain = _by_outcome(SupplyStack(FAST_STACK, 0.95).estimate(data))[
        MEAN_PRICE
    ]
    commit = _by_outcome(
        SupplyStack(FAST_STACK, 0.95, "commit").estimate(data)
    )[MEAN_PRICE]
    truth = float(-0.05 * net.mean())
    assert commit.estimate == pytest.approx(truth, rel=0.1)
    assert abs(plain.estimate) < 0.5 * abs(truth)
    assert commit.estimator_id == "supply_stack_commit"
    with pytest.raises(ValueError, match="shifter"):
        SupplyStack(FAST_STACK, 0.95, "other")


def test_spline_knots_leave_data_in_every_segment() -> None:
    # Two fifths of the hours sit exactly at a floor of 40 MW, as
    # thermal output does at its must-run level.
    rng = np.random.default_rng(7)
    values = np.r_[np.full(400, 40.0), rng.uniform(40.0, 1000.0, 600)]
    knots = spline_knots(values, 9)
    edges = np.r_[-np.inf, knots, np.inf]
    counts = np.histogram(values, bins=edges)[0]
    assert np.all(counts >= 10)
    assert np.all(np.diff(knots) > 0)
    design = segment_columns(values, knots)
    assert np.linalg.matrix_rank(np.column_stack([np.ones(1000), design])) == (
        design.shape[1] + 1
    )
