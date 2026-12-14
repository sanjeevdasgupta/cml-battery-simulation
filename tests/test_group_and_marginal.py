import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.estimators.bid_based import BidBasedCounterfactual
from batsim.evaluation.group_and_marginal import (
    AVERAGE,
    DIRECT,
    DIRECT_MARGINAL,
    FLEET_FACTORS,
    GROUP_COLUMNS,
    MARGINAL,
    SCALING_COLUMNS,
    TOTAL,
    build_change_estimators,
    fleet_runs,
    fleet_scaling,
    group_effects,
    run_group_and_marginal,
    scaled_market,
)
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import true_effects
from batsim.inputs.days import InputDays
from batsim.market.offers import PriceSteps, with_owners_scaled
from batsim.observe import market_path, observe
from batsim.outcomes import OUTCOMES, outcome_effects
from batsim.seeds import SeedBundle
from batsim.simulation.counterfactuals import (
    with_fleet_scaled_fixed,
    without_battery_fixed,
)
from batsim.simulation.run import run_simulation


@pytest.fixture(scope="module")
def small_config(config: SimConfig) -> SimConfig:
    """One-week periods and a small bootstrap, to keep tests fast."""
    estimators = config.estimators
    return dataclasses.replace(
        config,
        simulation=dataclasses.replace(config.simulation, n_days=7),
        estimators=dataclasses.replace(
            estimators,
            supply_stack=dataclasses.replace(
                estimators.supply_stack,
                bootstrap_replications=3,
                bootstrap_block_days=2,
            ),
        ),
    )


def test_owner_steps_are_scaled_or_removed() -> None:
    steps = PriceSteps(
        np.array([10.0, 20.0, 30.0]),
        np.array([100.0, 50.0, 40.0]),
        np.array(["a", "b", "c"]),
    )
    changed = with_owners_scaled(steps, {"a": 0.0, "b": 2.0})
    assert list(changed.owners) == ["b", "c"]
    np.testing.assert_allclose(changed.quantities_mw, [100.0, 40.0])
    with pytest.raises(ValueError, match="non-negative"):
        with_owners_scaled(steps, {"a": -1.0})


def test_scaled_market_scales_power_and_energy(
    market: CalibratedMarket,
) -> None:
    larger = scaled_market(market, 1.5)
    for before, after in zip(market.batteries, larger.batteries, strict=True):
        assert after.power_mw == pytest.approx(1.5 * before.power_mw)
        assert after.energy_mwh == pytest.approx(1.5 * before.energy_mwh)
        assert after.name == before.name
    with pytest.raises(ValueError, match="positive"):
        scaled_market(market, 0.0)


def test_bid_based_is_exact_for_direct_effects(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    # Re-clearing the observed bids with one group removed, or with the
    # whole plan scaled, reproduces the simulation's own re-clearing.
    factual = run_simulation(
        small_config, market, days, SeedBundle.from_seed(3)
    )
    data = observe(factual, small_config)
    battery = factual.battery_plan.names[1]
    estimates = BidBasedCounterfactual().estimate_changes(
        data,
        {
            "group": {battery: 0.0},
            "up": dict.fromkeys(data.battery_names, 1.25),
        },
    )
    direct = true_effects(
        factual, without_battery_fixed(factual, small_config, battery)
    )
    scaled = outcome_effects(
        market_path(factual),
        market_path(with_fleet_scaled_fixed(factual, small_config, 1.25)),
    )
    for result in estimates["group"]:
        assert result.estimate == pytest.approx(
            direct[result.outcome], abs=1e-9
        )
    for result in estimates["up"]:
        assert result.estimate == pytest.approx(
            scaled[result.outcome], abs=1e-9
        )


def test_group_effects_compare_direct_estimates_with_both_targets(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    estimators = build_change_estimators(small_config)
    results = group_effects(small_config, market, days, 0, estimators)
    assert list(results.columns) == list(GROUP_COLUMNS)
    assert len(results) == (
        len(market.batteries) * len(OUTCOMES) * 2 * len(estimators)
    )
    bid_based = results[results["estimator"] == "bid_based"]
    direct = bid_based[bid_based["target"] == DIRECT]
    np.testing.assert_allclose(
        direct["estimate"], direct["true_effect"], atol=1e-9
    )
    assert set(results["target"]) == {DIRECT, TOTAL}
    summary = summarise(results, ("battery", "outcome", "target", "estimator"))
    assert len(summary) == len(results)


def test_fleet_scaling_reports_effects_per_hundred_mw(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    estimators = build_change_estimators(small_config)
    results = fleet_scaling(small_config, market, days, 0, estimators)
    assert list(results.columns) == list(SCALING_COLUMNS)
    factors = sorted(set(results["fleet_factor"]))
    assert factors == pytest.approx(list(FLEET_FACTORS[:-1]))
    assert len(results) == (
        len(factors) * len(OUTCOMES) * 2 * 2 * len(estimators)
    )
    bid_based = results[results["estimator"] == "bid_based"]
    # E4 recovers the quantities it targets exactly, with fixed offers.
    for quantity in (AVERAGE, DIRECT_MARGINAL):
        own = bid_based[
            (bid_based["quantity"] == quantity)
            & (bid_based["target"] == quantity)
        ]
        np.testing.assert_allclose(
            own["estimate"], own["true_effect"], atol=1e-6
        )
    # Each quantity is also compared with the true marginal effect,
    # which is the same truth whatever the quantity.
    marginal = bid_based[bid_based["target"] == MARGINAL]
    truth = marginal.pivot_table(
        index=["fleet_factor", "outcome"],
        columns="quantity",
        values="true_effect",
    )
    pd.testing.assert_series_equal(
        truth[AVERAGE], truth[DIRECT_MARGINAL], check_names=False
    )


def test_shared_runs_and_workers_do_not_change_results(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    # The group effects reuse the fleet-scaling run at today's size,
    # and replications may run in parallel; neither changes anything.
    config = dataclasses.replace(
        small_config,
        monte_carlo=dataclasses.replace(
            small_config.monte_carlo, n_replications=2
        ),
    )
    estimators = build_change_estimators(config)
    runs = fleet_runs(config, market, days, 1)
    separate = group_effects(config, market, days, 1, estimators)
    shared = group_effects(config, market, days, 1, estimators, runs[1.0])
    columns = [c for c in GROUP_COLUMNS if c != "runtime_s"]
    pd.testing.assert_frame_equal(separate[columns], shared[columns])
    groups, scaling = run_group_and_marginal(config, market, days, workers=2)
    pd.testing.assert_frame_equal(
        groups[groups["replication"] == 1][columns].reset_index(drop=True),
        separate[columns],
    )
    scaling_columns = [c for c in SCALING_COLUMNS if c != "runtime_s"]
    expected = fleet_scaling(config, market, days, 1, estimators, runs)
    pd.testing.assert_frame_equal(
        scaling[scaling["replication"] == 1][scaling_columns].reset_index(
            drop=True
        ),
        expected[scaling_columns],
    )
