import numpy as np
import pytest

from batsim.outcomes import (
    MEAN_CURTAILMENT,
    MEAN_PRICE,
    NEGATIVE_PRICE_SHARE,
    hourly_outcome,
)

PRICE = np.array([-20.0, 0.0, 50.0])
CURTAILMENT = np.array([100.0, 0.0, 0.0])


def test_outcomes_map_to_hourly_series() -> None:
    np.testing.assert_array_equal(
        hourly_outcome(MEAN_PRICE, PRICE, CURTAILMENT), PRICE
    )
    np.testing.assert_array_equal(
        hourly_outcome(MEAN_CURTAILMENT, PRICE, CURTAILMENT), CURTAILMENT
    )
    np.testing.assert_array_equal(
        hourly_outcome(NEGATIVE_PRICE_SHARE, PRICE, CURTAILMENT),
        [1.0, 0.0, 0.0],
    )


def test_unknown_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="unknown outcome"):
        hourly_outcome("mean_profit", PRICE, CURTAILMENT)
