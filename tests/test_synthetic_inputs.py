import dataclasses
from pathlib import Path

import numpy as np
import pytest

from batsim.config import SimConfig, load_config
from batsim.inputs.synthetic import ExogenousInputs, generate_synthetic_inputs
from batsim.seeds import SeedBundle

BASE = Path(__file__).resolve().parents[1] / "config" / "base.yaml"


@pytest.fixture(scope="module")
def config() -> SimConfig:
    return load_config(BASE)


@pytest.fixture(scope="module")
def inputs(config: SimConfig) -> ExogenousInputs:
    return generate_synthetic_inputs(config, SeedBundle.from_seed(1).weather)


def test_series_cover_the_configured_period(
    config: SimConfig, inputs: ExogenousInputs
) -> None:
    assert inputs.n_hours == config.simulation.n_hours
    assert inputs.timestamps[0] == np.datetime64("2025-01-01T00", "h")
    assert np.all(np.diff(inputs.timestamps) == np.timedelta64(1, "h"))


def test_same_seed_gives_same_series(config: SimConfig) -> None:
    first = generate_synthetic_inputs(config, SeedBundle.from_seed(5).weather)
    second = generate_synthetic_inputs(config, SeedBundle.from_seed(5).weather)
    np.testing.assert_array_equal(first.demand_mw, second.demand_mw)
    np.testing.assert_array_equal(
        first.wind_available_mw, second.wind_available_mw
    )
    np.testing.assert_array_equal(
        first.solar_available_mw, second.solar_available_mw
    )


def test_values_within_physical_limits(
    config: SimConfig, inputs: ExogenousInputs
) -> None:
    wind_capacity = config.synthetic_inputs.wind.capacity_mw
    solar_capacity = config.synthetic_inputs.solar.capacity_mw
    assert np.all(inputs.demand_mw > 0)
    assert np.all(inputs.wind_available_mw >= 0)
    assert np.all(inputs.wind_available_mw <= wind_capacity)
    assert np.all(inputs.solar_available_mw >= 0)
    assert np.all(inputs.solar_available_mw <= solar_capacity)


def test_no_solar_at_night(inputs: ExogenousInputs) -> None:
    hour = inputs.timestamps.astype(np.int64) % 24
    night = (hour < 6) | (hour >= 20)
    assert np.all(inputs.solar_available_mw[night] == 0)
    assert np.all(inputs.solar_available_mw[hour == 12] > 0)


def test_averages_match_parameters(
    config: SimConfig, inputs: ExogenousInputs
) -> None:
    demand = config.synthetic_inputs.demand
    wind = config.synthetic_inputs.wind
    assert inputs.demand_mw.mean() == pytest.approx(demand.mean_mw, rel=0.02)
    wind_factor = inputs.wind_available_mw.mean() / wind.capacity_mw
    assert wind_factor == pytest.approx(wind.mean_capacity_factor, abs=0.1)


def test_demand_peaks_at_configured_hour(
    config: SimConfig, inputs: ExogenousInputs
) -> None:
    hour = inputs.timestamps.astype(np.int64) % 24
    hourly_means = [inputs.demand_mw[hour == h].mean() for h in range(24)]
    assert (
        int(np.argmax(hourly_means))
        == config.synthetic_inputs.demand.peak_hour
    )


def test_series_are_read_only(inputs: ExogenousInputs) -> None:
    with pytest.raises(ValueError):
        inputs.demand_mw[0] = 0.0


def test_inconsistent_lengths_rejected(inputs: ExogenousInputs) -> None:
    with pytest.raises(ValueError, match="same length"):
        dataclasses.replace(inputs, demand_mw=np.ones(3))


def test_start_mid_day_keeps_days_aligned(config: SimConfig) -> None:
    shifted = dataclasses.replace(
        config,
        simulation=dataclasses.replace(
            config.simulation, start="2025-01-01T13:00", n_hours=48
        ),
    )
    inputs = generate_synthetic_inputs(
        shifted, SeedBundle.from_seed(2).weather
    )
    hour = inputs.timestamps.astype(np.int64) % 24
    assert hour[0] == 13
    assert np.all(inputs.solar_available_mw[(hour < 6) | (hour >= 20)] == 0)
