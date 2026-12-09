import numpy as np
import pytest

from batsim.outcomes import (
    EVENING_PEAK_PRICE,
    MEAN_CURTAILMENT,
    MEAN_PRICE,
    NEGATIVE_PRICE_SHARE,
    hourly_outcome,
    outcome_hours,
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


def test_evening_peak_covers_six_to_nine_pm() -> None:
    timestamps = np.datetime64("2025-01-01T00", "h") + np.arange(48)
    hours = outcome_hours(EVENING_PEAK_PRICE, timestamps)
    assert hours.sum() == 6
    assert list(np.flatnonzero(hours)[:3]) == [18, 19, 20]
    assert outcome_hours(MEAN_PRICE, timestamps).all()
    with pytest.raises(ValueError):
        outcome_hours("median_price", timestamps)
