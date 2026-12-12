import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import (
    LONG_RUN,
    RESULT_COLUMNS,
    SHORT_RUN,
    build_estimators,
    replace_estimators,
    run_monte_carlo,
    select_estimators,
)
from batsim.inputs.days import InputDays
from batsim.outcomes import OUTCOMES


@pytest.fixture(scope="module")
def small_config(config: SimConfig) -> SimConfig:
    """Two replications of one week, with a small bootstrap."""
    estimators = config.estimators
    return dataclasses.replace(
        config,
        simulation=dataclasses.replace(config.simulation, n_days=7),
        monte_carlo=dataclasses.replace(config.monte_carlo, n_replications=2),
        estimators=dataclasses.replace(
            estimators,
            ml_counterfactual=dataclasses.replace(
                estimators.ml_counterfactual,
                n_estimators=50,
                bootstrap_replications=3,
                bootstrap_block_days=2,
            ),
        ),
    )


def test_one_row_per_replication_outcome_horizon_and_estimator(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    results = run_monte_carlo(small_config, market, days)
    assert list(results.columns) == list(RESULT_COLUMNS)
    n_estimators = len(build_estimators(small_config))
    assert len(results) == 2 * len(OUTCOMES) * 2 * n_estimators
    assert set(results["horizon"]) == {SHORT_RUN, LONG_RUN}
    assert results["seed"].nunique() == 2


def test_replications_are_reproducible(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    first = run_monte_carlo(small_config, market, days)
    second = run_monte_carlo(small_config, market, days)
    np.testing.assert_array_equal(
        first["estimate"].to_numpy(), second["estimate"].to_numpy()
    )


def test_bid_based_is_exact_with_fixed_offers(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    summary = summarise(run_monte_carlo(small_config, market, days))
    bid_based = summary[summary["estimator"] == "bid_based"]
    assert np.all(np.abs(bid_based["bias"]) < 1e-9)
    assert np.all(bid_based["coverage"] == 1.0)


def test_carryover_bias_is_recorded_for_the_switchback_only(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    results = run_monte_carlo(small_config, market, days)
    switchback = results["estimator"] == "switchback"
    assert results.loc[~switchback, "carryover_bias"].isna().all()
    assert np.isfinite(results.loc[switchback, "carryover_bias"]).all()


def test_subset_of_estimators_replaces_their_rows_only(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    full = run_monte_carlo(small_config, market, days)
    subset = run_monte_carlo(small_config, market, days, ["switchback"])
    assert set(subset["estimator"]) == {"switchback"}
    shifted = subset.assign(estimate=subset["estimate"] + 1.0)
    updated = replace_estimators(full.drop(columns="carryover_bias"), shifted)
    assert list(updated.columns) == list(RESULT_COLUMNS)
    assert len(updated) == len(full)
    is_switchback = updated["estimator"] == "switchback"
    np.testing.assert_allclose(
        np.sort(updated.loc[is_switchback, "estimate"]),
        np.sort(full.loc[full["estimator"] == "switchback", "estimate"] + 1),
    )
    others = updated[~is_switchback].drop(columns="carryover_bias")
    expected = full[full["estimator"] != "switchback"].drop(
        columns="carryover_bias"
    )
    pd.testing.assert_frame_equal(
        others.reset_index(drop=True), expected.reset_index(drop=True)
    )


def test_replace_estimators_rejects_other_replications(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    subset = run_monte_carlo(small_config, market, days, ["switchback"])
    other = subset.assign(seed=subset["seed"] + 1)
    with pytest.raises(ValueError, match="different replications"):
        replace_estimators(subset, other)


def test_unknown_estimator_is_rejected(small_config: SimConfig) -> None:
    with pytest.raises(ValueError, match="unknown estimators"):
        select_estimators(build_estimators(small_config), ["oracle"])


def test_parallel_replications_match_a_single_process(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    single = run_monte_carlo(small_config, market, days, ["bid_based"])
    parallel = run_monte_carlo(
        small_config, market, days, ["bid_based"], workers=2
    )
    pd.testing.assert_frame_equal(
        single.drop(columns="runtime_s"), parallel.drop(columns="runtime_s")
    )
