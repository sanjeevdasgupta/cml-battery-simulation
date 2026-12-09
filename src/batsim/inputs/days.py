"""Hourly inputs resampled from historical days.

Each simulated period covers a run of consecutive calendar days that
starts on a random date within the data period. For every simulated
day a historical day is drawn from the same time of year (within a
window of days either side, from any year in the data) and all of its
hourly series are carried over together. Resampling whole days keeps
the dependence within each day, as in the block bootstrap for
dependent data (Künsch, 1989, The jackknife and the bootstrap for
general stationary observations, Annals of Statistics 17(3),
1217-1241, https://doi.org/10.1214/aos/1176347265); drawing from the
same time of year keeps the seasonal pattern.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import pandas as pd

from batsim.config import DataConfig
from batsim.data.prepare import data_period
from batsim.types import FloatArray, IntArray

HOURS_PER_DAY = 24
DAYS_PER_YEAR = 365
SERIES = (
    "demand_mw",
    "wind_available_mw",
    "solar_available_mw",
    "neighbour_price_aud_per_mwh",
    "price_shock_aud_per_mwh",
    "import_limit_mw",
    "export_limit_mw",
    "forecast_demand_mw",
    "forecast_wind_available_mw",
    "forecast_solar_available_mw",
    "raise_price_aud_per_mw_h",
    "lower_price_aud_per_mw_h",
    "raise_limit_mw",
    "lower_limit_mw",
    "raise_regulation_share",
    "lower_regulation_share",
    "thermal_committed_mw",
)


@dataclasses.dataclass(frozen=True)
class ExogenousInputs:
    """Hourly inputs that do not depend on the market outcome.

    All arrays have one entry per hour and are read-only.

    Attributes
    ----------
    timestamps : numpy.ndarray of datetime64[h]
        Start of each simulated hour, NEM time.
    demand_mw : numpy.ndarray of float
        Operational demand, net of rooftop solar, MW. Can be negative.
    wind_available_mw, solar_available_mw : numpy.ndarray of float
        Wind and utility-scale solar output that could be generated,
        MW.
    neighbour_price_aud_per_mwh : numpy.ndarray of float
        Price in the neighbouring region, AUD/MWh.
    price_shock_aud_per_mwh : numpy.ndarray of float
        Part of the price the thermal offer curve does not explain,
        AUD/MWh; shifts thermal offers when price shocks are on.
    import_limit_mw, export_limit_mw : numpy.ndarray of float
        Limits on flow into and out of the region over its
        interconnectors, MW.
    forecast_demand_mw, forecast_wind_available_mw,
    forecast_solar_available_mw : numpy.ndarray of float
        AEMO's forecasts of demand and of wind and solar availability,
        made just before each day starts, MW.
    raise_price_aud_per_mw_h, lower_price_aud_per_mw_h : numpy.ndarray of float
        Price of capacity reserved to raise or to lower output, summed
        over the FCAS services in each direction, AUD/MW/h.
    raise_limit_mw, lower_limit_mw : numpy.ndarray of float
        Most capacity the batteries can sell to raise or to lower: the
        capacity the real fleet had enabled that hour, MW.
    raise_regulation_share, lower_regulation_share : numpy.ndarray of float
        Share of that enabled capacity that was regulation, which is
        called on to deliver energy (0 to 1).
    thermal_committed_mw : numpy.ndarray of float
        Registered capacity of the thermal units generating in the
        historical hour, MW: committed capacity as an analyst can
        build it from published unit output.
    source_days : numpy.ndarray of datetime64[D]
        Historical day each simulated day was drawn from.
    """

    timestamps: npt.NDArray[np.datetime64]
    demand_mw: FloatArray
    wind_available_mw: FloatArray
    solar_available_mw: FloatArray
    neighbour_price_aud_per_mwh: FloatArray
    price_shock_aud_per_mwh: FloatArray
    import_limit_mw: FloatArray
    export_limit_mw: FloatArray
    forecast_demand_mw: FloatArray
    forecast_wind_available_mw: FloatArray
    forecast_solar_available_mw: FloatArray
    raise_price_aud_per_mw_h: FloatArray
    lower_price_aud_per_mw_h: FloatArray
    raise_limit_mw: FloatArray
    lower_limit_mw: FloatArray
    raise_regulation_share: FloatArray
    lower_regulation_share: FloatArray
    thermal_committed_mw: FloatArray
    source_days: npt.NDArray[np.datetime64]

    def __post_init__(self) -> None:
        """Check lengths and signs, then make the arrays read-only."""
        n_hours = len(self.timestamps)
        series = (
            self.demand_mw,
            self.wind_available_mw,
            self.solar_available_mw,
            self.neighbour_price_aud_per_mwh,
            self.price_shock_aud_per_mwh,
            self.import_limit_mw,
            self.export_limit_mw,
            self.forecast_demand_mw,
            self.forecast_wind_available_mw,
            self.forecast_solar_available_mw,
            self.raise_price_aud_per_mw_h,
            self.lower_price_aud_per_mw_h,
            self.raise_limit_mw,
            self.lower_limit_mw,
            self.raise_regulation_share,
            self.lower_regulation_share,
            self.thermal_committed_mw,
        )
        if any(len(values) != n_hours for values in series):
            raise ValueError("all input series must have the same length")
        if np.any(self.wind_available_mw < 0) or np.any(
            self.solar_available_mw < 0
        ):
            raise ValueError("wind and solar availability must be >= 0")
        for values in (self.timestamps, *series, self.source_days):
            values.flags.writeable = False

    @property
    def n_hours(self) -> int:
        """Number of hours covered."""
        return len(self.timestamps)

    def hours(self, start: int, stop: int) -> ExogenousInputs:
        """Return the inputs of hours ``start`` to ``stop`` (exclusive).

        ``source_days`` keeps the days the selected hours fall on.
        """
        hourly = {
            field.name: getattr(self, field.name)[start:stop]
            for field in dataclasses.fields(self)
            if field.name != "source_days"
        }
        first_day = start // HOURS_PER_DAY
        last_day = -(-stop // HOURS_PER_DAY)
        return ExogenousInputs(
            **hourly, source_days=self.source_days[first_day:last_day]
        )


@dataclasses.dataclass(frozen=True)
class InputDays:
    """Complete historical days available for resampling.

    Attributes
    ----------
    days : numpy.ndarray of datetime64[D]
        Date of each historical day.
    values : numpy.ndarray of float
        Hourly values, shape (days, 24, series), with the series in
        the order of ``SERIES``.
    first_start, last_start : numpy.datetime64
        Earliest and latest date a simulated period may start on.
    """

    days: npt.NDArray[np.datetime64]
    values: FloatArray
    first_start: np.datetime64
    last_start: np.datetime64


def load_input_days(
    hourly: pd.DataFrame, data: DataConfig, n_days: int
) -> InputDays:
    """Collect the complete days of the data period.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs indexed by hour start, with a
        ``price_shock_aud_per_mwh`` column.
    data : DataConfig
        Data period.
    n_days : int
        Length of a simulated period in days; periods must end within
        the data period.

    Returns
    -------
    InputDays
    """
    first = np.datetime64(data.period_start, "D")
    last = np.datetime64(data.period_end, "D") - np.timedelta64(n_days, "D")
    if last < first:
        raise ValueError("the data period is shorter than a simulated period")
    period = data_period(hourly, data)
    hours = pd.DatetimeIndex(period.index)
    counts = pd.Series(1, index=hours).groupby(hours.floor("D")).sum()
    complete = counts.index[counts == HOURS_PER_DAY]
    keep = hours.floor("D").isin(complete)
    values = (
        period.loc[keep, list(SERIES)]
        .to_numpy(dtype=np.float64)
        .reshape(len(complete), HOURS_PER_DAY, len(SERIES))
    )
    return InputDays(
        days=complete.to_numpy().astype("datetime64[D]"),
        values=values,
        first_start=first,
        last_start=last,
    )


def draw_inputs(
    pool: InputDays, n_days: int, window_days: int, rng: np.random.Generator
) -> ExogenousInputs:
    """Draw one simulated period of hourly inputs.

    Parameters
    ----------
    pool : InputDays
        Historical days to draw from.
    n_days : int
        Number of simulated days.
    window_days : int
        A simulated day draws from historical days at most this many
        days earlier or later in the year.
    rng : numpy.random.Generator
        Random stream for the start date and the drawn days.

    Returns
    -------
    ExogenousInputs
    """
    n_starts = int((pool.last_start - pool.first_start).astype(int)) + 1
    start = pool.first_start + np.timedelta64(int(rng.integers(n_starts)), "D")
    dates = start + np.arange(n_days).astype("timedelta64[D]")
    chosen = np.array(
        [
            rng.choice(_same_time_of_year(pool.days, date, window_days))
            for date in dates
        ]
    )
    values = pool.values[chosen].reshape(n_days * HOURS_PER_DAY, len(SERIES))
    timestamps = dates.astype("datetime64[h]")[:, None] + np.arange(
        HOURS_PER_DAY
    ).astype("timedelta64[h]")
    return ExogenousInputs(
        timestamps=timestamps.ravel(),
        demand_mw=values[:, 0].copy(),
        wind_available_mw=values[:, 1].copy(),
        solar_available_mw=values[:, 2].copy(),
        neighbour_price_aud_per_mwh=values[:, 3].copy(),
        price_shock_aud_per_mwh=values[:, 4].copy(),
        import_limit_mw=values[:, 5].copy(),
        export_limit_mw=values[:, 6].copy(),
        forecast_demand_mw=values[:, 7].copy(),
        forecast_wind_available_mw=values[:, 8].copy(),
        forecast_solar_available_mw=values[:, 9].copy(),
        raise_price_aud_per_mw_h=values[:, 10].copy(),
        lower_price_aud_per_mw_h=values[:, 11].copy(),
        raise_limit_mw=values[:, 12].copy(),
        lower_limit_mw=values[:, 13].copy(),
        raise_regulation_share=values[:, 14].copy(),
        lower_regulation_share=values[:, 15].copy(),
        thermal_committed_mw=values[:, 16].copy(),
        source_days=pool.days[chosen],
    )


def _same_time_of_year(
    days: npt.NDArray[np.datetime64], date: np.datetime64, window_days: int
) -> IntArray:
    """Return the indices of days within the window around ``date``."""
    day_of_year = _day_of_year(days)
    gap = np.abs(day_of_year - _day_of_year(np.array([date]))[0])
    circular_gap = np.minimum(gap, DAYS_PER_YEAR - gap)
    candidates = np.flatnonzero(circular_gap <= window_days)
    if len(candidates) == 0:
        raise ValueError(f"no historical day within the window of {date}")
    return candidates


def _day_of_year(days: npt.NDArray[np.datetime64]) -> IntArray:
    """Return the day of the year of each date, starting at 0."""
    years = days.astype("datetime64[Y]")
    day: IntArray = (days - years.astype("datetime64[D]")).astype(np.intp)
    return day


def as_forecast(
    inputs: ExogenousInputs, error_scale: float
) -> ExogenousInputs:
    """Return the inputs as the batteries foresee them.

    Demand and wind and solar availability are moved from their actual
    values towards (and, for a scale above 1, beyond) AEMO's forecasts:
    actual plus ``error_scale`` times the forecast error. A scale of 0
    gives perfect foresight, 1 the real forecasts. Availability is kept
    non-negative. Everything else is unchanged.

    Parameters
    ----------
    inputs : ExogenousInputs
        Actual inputs of the period.
    error_scale : float
        Factor applied to the forecast errors.

    Returns
    -------
    ExogenousInputs
    """

    def foreseen(actual: FloatArray, forecast: FloatArray) -> FloatArray:
        moved: FloatArray = actual + error_scale * (forecast - actual)
        return moved

    return dataclasses.replace(
        inputs,
        demand_mw=foreseen(inputs.demand_mw, inputs.forecast_demand_mw),
        wind_available_mw=np.maximum(
            foreseen(
                inputs.wind_available_mw, inputs.forecast_wind_available_mw
            ),
            0.0,
        ),
        solar_available_mw=np.maximum(
            foreseen(
                inputs.solar_available_mw, inputs.forecast_solar_available_mw
            ),
            0.0,
        ),
    )
