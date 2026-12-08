"""Synthetic hourly demand, wind and solar series.

These series have the main features of the real inputs (a daily
demand cycle, persistent wind, solar output only in daylight, and
day-to-day variation in cloud cover) but are generated from a few
parameters. They are used to develop and test the simulation and the
estimators before historical data are used.
"""

from __future__ import annotations

import dataclasses
import datetime

import numpy as np
import numpy.typing as npt

from batsim.config import (
    DemandProfile,
    SimConfig,
    SolarProfile,
    WindProfile,
)

HOURS_PER_DAY = 24

FloatArray = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class ExogenousInputs:
    """Hourly inputs that do not depend on the market outcome.

    All arrays have one entry per hour and are read-only.

    Attributes
    ----------
    timestamps : numpy.ndarray of datetime64[h]
        Start of each hour, NEM time.
    demand_mw : numpy.ndarray of float
        Electricity demand, MW.
    wind_available_mw : numpy.ndarray of float
        Wind output that could be generated, MW.
    solar_available_mw : numpy.ndarray of float
        Utility-scale solar output that could be generated, MW.
    """

    timestamps: npt.NDArray[np.datetime64]
    demand_mw: FloatArray
    wind_available_mw: FloatArray
    solar_available_mw: FloatArray

    def __post_init__(self) -> None:
        """Check lengths and signs, then make the arrays read-only."""
        n_hours = len(self.timestamps)
        series = (
            self.demand_mw,
            self.wind_available_mw,
            self.solar_available_mw,
        )
        if any(len(values) != n_hours for values in series):
            raise ValueError("all input series must have the same length")
        if any(np.any(values < 0) for values in series):
            raise ValueError("input series must be non-negative")
        for values in (self.timestamps, *series):
            values.flags.writeable = False

    @property
    def n_hours(self) -> int:
        """Number of hours covered."""
        return len(self.timestamps)


def generate_synthetic_inputs(
    config: SimConfig, rng: np.random.Generator
) -> ExogenousInputs:
    """Generate synthetic hourly demand, wind and solar series.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; uses ``simulation`` and
        ``synthetic_inputs``.
    rng : numpy.random.Generator
        Weather random stream of the replication.

    Returns
    -------
    ExogenousInputs
        Hourly series for ``config.simulation.n_hours`` hours.
    """
    start = datetime.datetime.fromisoformat(config.simulation.start)
    timestamps = np.datetime64(start, "h") + np.arange(
        config.simulation.n_hours
    )
    hour_of_day = (timestamps.astype(np.int64) % HOURS_PER_DAY).astype(
        np.float64
    )
    days = timestamps.astype("datetime64[D]")
    day_index = (days - days[0]).astype(np.int64)
    profiles = config.synthetic_inputs
    return ExogenousInputs(
        timestamps=timestamps,
        demand_mw=_demand_mw(profiles.demand, hour_of_day, rng),
        wind_available_mw=_wind_mw(profiles.wind, len(timestamps), rng),
        solar_available_mw=_solar_mw(
            profiles.solar, hour_of_day, day_index, rng
        ),
    )


def _demand_mw(
    profile: DemandProfile,
    hour_of_day: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Daily cosine around the mean plus normal noise, at least zero."""
    phase = 2.0 * np.pi * (hour_of_day - profile.peak_hour) / HOURS_PER_DAY
    daily_cycle = profile.daily_amplitude_share * np.cos(phase)
    noise = rng.normal(0.0, profile.noise_sd_mw, size=len(hour_of_day))
    demand = profile.mean_mw * (1.0 + daily_cycle) + noise
    return np.maximum(demand, 0.0)


def _wind_mw(
    profile: WindProfile, n_hours: int, rng: np.random.Generator
) -> FloatArray:
    """First-order autoregressive capacity factor, cut off at 0 and 1."""
    shocks = rng.normal(0.0, profile.noise_sd, size=n_hours)
    capacity_factor = np.empty(n_hours)
    previous = profile.mean_capacity_factor
    for hour in range(n_hours):
        deviation = previous - profile.mean_capacity_factor
        current = (
            profile.mean_capacity_factor
            + profile.persistence * deviation
            + shocks[hour]
        )
        previous = min(max(current, 0.0), 1.0)
        capacity_factor[hour] = previous
    return profile.capacity_mw * capacity_factor


def _solar_mw(
    profile: SolarProfile,
    hour_of_day: FloatArray,
    day_index: npt.NDArray[np.int64],
    rng: np.random.Generator,
) -> FloatArray:
    """Half-sine over daylight hours, scaled by a daily clearness factor.

    The sun's position is evaluated at the middle of each hour.
    ``day_index`` numbers the calendar days of the period from 0.
    """
    day_length = profile.sunset_hour - profile.sunrise_hour
    position = (hour_of_day + 0.5 - profile.sunrise_hour) / day_length
    clear_sky = np.where(
        (position > 0.0) & (position < 1.0), np.sin(np.pi * position), 0.0
    )
    daily_clearness = rng.uniform(
        profile.min_daily_clearness, 1.0, size=int(day_index[-1]) + 1
    )
    return profile.capacity_mw * clear_sky * daily_clearness[day_index]
