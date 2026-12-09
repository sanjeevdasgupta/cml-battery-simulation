import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import (
    LONG_RUN,
    RESULT_COLUMNS,
    SHORT_RUN,
    run_monte_carlo,
)
from batsim.inputs.days import InputDays
from batsim.outcomes import OUTCOMES


@pytest.fixture(scope="module")
def small_config(config: SimConfig) -> SimConfig:
    """Two replications of one week, to keep the test fast."""
    return dataclasses.replace(
        config,
        simulation=dataclasses.replace(config.simulation, n_days=7),
        monte_carlo=dataclasses.replace(config.monte_carlo, n_replications=2),
    )


def test_one_row_per_replication_outcome_horizon_and_estimator(
    small_config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    results = run_monte_carlo(small_config, market, days)
    assert list(results.columns) == list(RESULT_COLUMNS)
    assert len(results) == 2 * len(OUTCOMES) * 2 * 2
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
