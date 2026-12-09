import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.config import SimConfig
from batsim.inputs.days import (
    HOURS_PER_DAY,
    InputDays,
    as_forecast,
    draw_inputs,
    load_input_days,
)


def test_pool_holds_only_complete_days(days: InputDays) -> None:
    assert days.values.shape == (len(days.days), HOURS_PER_DAY, 17)
    assert not np.isnan(days.values).any()
    # 30 September 2025 has missing hours and is left out.
    assert np.datetime64("2025-09-30") not in days.days


def test_period_is_consecutive_hours_within_data(days: InputDays) -> None:
    inputs = draw_inputs(days, 90, 15, np.random.default_rng(1))
    assert inputs.n_hours == 90 * HOURS_PER_DAY
    steps = np.diff(inputs.timestamps).astype(int)
    assert np.all(steps == 1)
    first_day = inputs.timestamps[0].astype("datetime64[D]")
    assert days.first_start <= first_day <= days.last_start


def test_drawn_days_come_from_the_same_time_of_year(days: InputDays) -> None:
    inputs = draw_inputs(days, 90, 15, np.random.default_rng(2))
    simulated = inputs.timestamps[::HOURS_PER_DAY].astype("datetime64[D]")
    for date, source in zip(simulated, inputs.source_days, strict=True):
        gap = abs(
            pd.Timestamp(date).day_of_year - pd.Timestamp(source).day_of_year
        )
        assert min(gap, 365 - gap) <= 15


def test_drawn_series_match_the_source_day(
    days: InputDays, hourly: pd.DataFrame
) -> None:
    inputs = draw_inputs(days, 3, 15, np.random.default_rng(3))
    source = pd.Timestamp(inputs.source_days[1])
    day = hourly.loc[source : source + pd.Timedelta(hours=23)]
    np.testing.assert_allclose(
        inputs.demand_mw[HOURS_PER_DAY : 2 * HOURS_PER_DAY],
        day["demand_mw"].to_numpy(),
    )
    np.testing.assert_allclose(
        inputs.neighbour_price_aud_per_mwh[HOURS_PER_DAY : 2 * HOURS_PER_DAY],
        day["neighbour_price_aud_per_mwh"].to_numpy(),
    )


def test_same_seed_gives_same_inputs(days: InputDays) -> None:
    first = draw_inputs(days, 10, 15, np.random.default_rng(4))
    second = draw_inputs(days, 10, 15, np.random.default_rng(4))
    np.testing.assert_array_equal(first.source_days, second.source_days)


def test_period_longer_than_data_is_rejected(
    hourly: pd.DataFrame, base_config: SimConfig
) -> None:
    short = dataclasses.replace(
        base_config.data, period_start="2025-01-01", period_end="2025-01-10"
    )
    with pytest.raises(ValueError, match="shorter"):
        load_input_days(hourly, short, n_days=30)


def test_forecast_view_scales_the_real_errors(days: InputDays) -> None:
    inputs = draw_inputs(days, 3, 15, np.random.default_rng(6))
    exact = as_forecast(inputs, 0.0)
    np.testing.assert_allclose(exact.demand_mw, inputs.demand_mw)
    real = as_forecast(inputs, 1.0)
    np.testing.assert_allclose(real.demand_mw, inputs.forecast_demand_mw)
    doubled = as_forecast(inputs, 2.0)
    np.testing.assert_allclose(
        doubled.demand_mw - inputs.demand_mw,
        2.0 * (inputs.forecast_demand_mw - inputs.demand_mw),
    )
    assert np.all(doubled.wind_available_mw >= 0.0)
    np.testing.assert_array_equal(doubled.timestamps, inputs.timestamps)
