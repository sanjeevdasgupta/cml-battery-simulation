import dataclasses

import numpy as np
import pytest

from batsim.outcomes import (
    EVENING_PEAK_PRICE,
    MEAN_CURTAILMENT,
    MEAN_PRICE,
    NEGATIVE_PRICE_SHARE,
    OUTCOMES,
    RENEWABLE_REVENUE,
    SOLAR_CAPTURE_PRICE,
    WIND_CAPTURE_PRICE,
    MarketPath,
    outcome_effects,
    outcome_hours,
    outcome_value,
)

# Four hours: a negative-price solar hour with curtailment, a calm
# hour, a windy hour and an expensive evening hour.
PATH = MarketPath(
    timestamps=np.datetime64("2025-01-01T12", "h") + np.array([0, 1, 2, 6]),
    price_aud_per_mwh=np.array([-20.0, 40.0, 60.0, 200.0]),
    wind_available_mw=np.array([100.0, 100.0, 300.0, 50.0]),
    solar_available_mw=np.array([400.0, 200.0, 100.0, 0.0]),
    wind_dispatch_mw=np.array([100.0, 100.0, 300.0, 50.0]),
    solar_dispatch_mw=np.array([300.0, 200.0, 100.0, 0.0]),
)


def test_capture_prices_weight_the_price_by_dispatched_output() -> None:
    # Solar: (-20*300 + 40*200 + 60*100) / 600 = 8000 / 600.
    assert outcome_value(SOLAR_CAPTURE_PRICE, PATH) == pytest.approx(
        8000 / 600
    )
    # Wind: (-20*100 + 40*100 + 60*300 + 200*50) / 550 = 30000 / 550.
    assert outcome_value(WIND_CAPTURE_PRICE, PATH) == pytest.approx(
        30000 / 550
    )


def test_revenue_per_available_mwh_counts_curtailed_output() -> None:
    # Revenue 8000 + 30000 over 1250 MWh available (100 MWh curtailed).
    assert outcome_value(RENEWABLE_REVENUE, PATH) == pytest.approx(
        38000 / 1250
    )
    assert outcome_value(MEAN_CURTAILMENT, PATH) == pytest.approx(25.0)


def test_price_outcomes() -> None:
    assert outcome_value(MEAN_PRICE, PATH) == pytest.approx(70.0)
    assert outcome_value(NEGATIVE_PRICE_SHARE, PATH) == pytest.approx(0.25)
    # Only the hour starting at 18:00 is in the evening peak.
    assert outcome_value(EVENING_PEAK_PRICE, PATH) == pytest.approx(200.0)


def test_capture_price_without_output_is_not_a_number() -> None:
    night = PATH.take(np.array([3]))
    assert np.isnan(outcome_value(SOLAR_CAPTURE_PRICE, night))


def test_effects_are_differences_of_values() -> None:
    lower = dataclasses.replace(
        PATH, price_aud_per_mwh=PATH.price_aud_per_mwh - 10.0
    )
    effects = outcome_effects(PATH, lower)
    assert list(effects) == list(OUTCOMES)
    assert effects[MEAN_PRICE] == pytest.approx(10.0)
    assert effects[SOLAR_CAPTURE_PRICE] == pytest.approx(10.0)
    assert effects[MEAN_CURTAILMENT] == pytest.approx(0.0)


def test_removing_battery_changes_keeps_dispatch_feasible() -> None:
    without = PATH.without_battery_changes(
        price_change=np.full(4, 5.0),
        wind_curtailment_change=np.full(4, -1000.0),
        solar_curtailment_change=np.full(4, 1000.0),
    )
    np.testing.assert_allclose(
        without.price_aud_per_mwh, PATH.price_aud_per_mwh - 5.0
    )
    # Curtailment can neither turn negative nor exceed availability.
    np.testing.assert_allclose(without.wind_dispatch_mw, 0.0)
    np.testing.assert_allclose(
        without.solar_dispatch_mw, PATH.solar_available_mw
    )


def test_where_combines_two_paths() -> None:
    other = dataclasses.replace(PATH, price_aud_per_mwh=np.zeros(4))
    mask = np.array([True, False, True, False])
    combined = PATH.where(mask, other)
    np.testing.assert_allclose(
        combined.price_aud_per_mwh, [-20.0, 0.0, 60.0, 0.0]
    )


def test_unknown_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="unknown outcome"):
        outcome_value("mean_profit", PATH)
    with pytest.raises(ValueError, match="unknown outcome"):
        outcome_hours("median_price", PATH.timestamps)


def test_evening_peak_covers_six_to_nine_pm() -> None:
    timestamps = np.datetime64("2025-01-01T00", "h") + np.arange(48)
    hours = outcome_hours(EVENING_PEAK_PRICE, timestamps)
    assert hours.sum() == 6
    assert list(np.flatnonzero(hours)[:3]) == [18, 19, 20]
    assert outcome_hours(MEAN_PRICE, timestamps).all()
