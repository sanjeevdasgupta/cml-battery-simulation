"""Compare simulated markets with the real one (validation, C4).

Each simulated period is built from historical days. Every statistic
is computed in the same way on the simulated hours and on the real
hours of the same historical days, so differences come from the model
rather than from different weather or demand. Statistics the
calibration targets are marked, so that it is clear which matches are
built in; the others are untargeted checks.

The real battery fleet grew during the data period, while the
simulation uses the July 2026 fleet throughout, so statistics that
batteries move (prices, curtailment) are expected to differ somewhat.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from batsim.outcomes import EVENING_PEAK_HOURS
from batsim.simulation.run import SimResult
from batsim.types import FloatArray

MIDDAY_HOURS = (10, 11, 12, 13, 14, 15)
"""Hours of the day (start, NEM time) counted as the middle of the
day for the timing of curtailment."""
LIMIT_TOLERANCE_MW = 5.0
"""Flow within this distance of an interconnector limit counts as at
the limit, MW."""
HIGH_PRICE_AUD_PER_MWH = 300.0
"""Price above which an hour counts as high priced, AUD/MWh; AEMO
counts prices above it as cap return (Quarterly Energy Dynamics Q3
2025, p. 12, footnote 7)."""


@dataclasses.dataclass(frozen=True)
class MarketHours:
    """Hourly market data in a form shared by simulated and real data.

    Attributes
    ----------
    hour_of_day : numpy.ndarray of int
        Hour of the day each hour starts at, NEM time.
    price_aud_per_mwh : numpy.ndarray of float
        Energy price, AUD/MWh.
    curtailment_mw : numpy.ndarray of float
        Wind and solar output available but not dispatched, MW.
    wind_dispatch_mw, solar_dispatch_mw : numpy.ndarray of float
        Dispatched wind and solar output, MW.
    import_mw, export_mw : numpy.ndarray of float
        Flow into and out of the region, MW.
    import_limit_mw, export_limit_mw : numpy.ndarray of float
        Interconnector limits, MW.
    battery_energy_revenue_aud : numpy.ndarray of float
        Batteries' energy revenue (price times discharging minus
        charging), AUD.
    battery_reserve_revenue_aud : numpy.ndarray of float
        Batteries' revenue from reserve capacity, AUD.
    """

    hour_of_day: np.ndarray
    price_aud_per_mwh: FloatArray
    curtailment_mw: FloatArray
    wind_dispatch_mw: FloatArray
    solar_dispatch_mw: FloatArray
    import_mw: FloatArray
    export_mw: FloatArray
    import_limit_mw: FloatArray
    export_limit_mw: FloatArray
    battery_energy_revenue_aud: FloatArray
    battery_reserve_revenue_aud: FloatArray


@dataclasses.dataclass(frozen=True)
class Statistic:
    """One validation statistic.

    Attributes
    ----------
    name : str
        Identifier.
    unit : str
        Unit of the value.
    targeted : bool
        Whether the calibration targets it.
    compute : callable
        Computes the value from market hours.
    """

    name: str
    unit: str
    targeted: bool
    compute: Callable[[MarketHours], float]


def _hourly_change_sd(hours: MarketHours) -> float:
    return float(np.diff(hours.price_aud_per_mwh).std())


def _share(mask: np.ndarray) -> float:
    return float(np.mean(mask))


def _midday_curtailment_share(hours: MarketHours) -> float:
    total = hours.curtailment_mw.sum()
    midday = np.isin(hours.hour_of_day, MIDDAY_HOURS)
    return float(hours.curtailment_mw[midday].sum() / total) if total else 0.0


def _capture_price(hours: MarketHours, output: FloatArray) -> float:
    """Output-weighted average price, AUD/MWh."""
    total = float(output.sum())
    return float((hours.price_aud_per_mwh * output).sum()) / total


def _reserve_revenue_share(hours: MarketHours) -> float:
    reserve = hours.battery_reserve_revenue_aud.sum()
    total = hours.battery_energy_revenue_aud.sum() + reserve
    return float(reserve / total) if total else 0.0


STATISTICS = (
    Statistic(
        "mean_price",
        "AUD/MWh",
        True,
        lambda h: float(h.price_aud_per_mwh.mean()),
    ),
    Statistic(
        "median_price",
        "AUD/MWh",
        True,
        lambda h: float(np.median(h.price_aud_per_mwh)),
    ),
    Statistic(
        "price_sd",
        "AUD/MWh",
        False,
        lambda h: float(h.price_aud_per_mwh.std()),
    ),
    Statistic("hourly_price_change_sd", "AUD/MWh", False, _hourly_change_sd),
    Statistic(
        "negative_price_share",
        "share of hours",
        False,
        lambda h: _share(h.price_aud_per_mwh < 0),
    ),
    Statistic(
        "high_price_share",
        "share of hours",
        False,
        lambda h: _share(h.price_aud_per_mwh > HIGH_PRICE_AUD_PER_MWH),
    ),
    Statistic(
        "evening_peak_price",
        "AUD/MWh",
        False,
        lambda h: float(
            h.price_aud_per_mwh[
                np.isin(h.hour_of_day, EVENING_PEAK_HOURS)
            ].mean()
        ),
    ),
    Statistic(
        "mean_curtailment",
        "MW",
        False,
        lambda h: float(h.curtailment_mw.mean()),
    ),
    Statistic(
        "solar_capture_price",
        "AUD/MWh",
        False,
        lambda h: _capture_price(h, h.solar_dispatch_mw),
    ),
    Statistic(
        "wind_capture_price",
        "AUD/MWh",
        False,
        lambda h: _capture_price(h, h.wind_dispatch_mw),
    ),
    Statistic(
        "midday_curtailment_share",
        "share of curtailment",
        False,
        _midday_curtailment_share,
    ),
    Statistic(
        "import_at_limit_share",
        "share of hours",
        False,
        lambda h: _share(
            h.import_mw >= h.import_limit_mw - LIMIT_TOLERANCE_MW
        ),
    ),
    Statistic(
        "export_at_limit_share",
        "share of hours",
        False,
        lambda h: _share(
            h.export_mw >= h.export_limit_mw - LIMIT_TOLERANCE_MW
        ),
    ),
    Statistic(
        "battery_reserve_revenue_share",
        "share of battery revenue",
        False,
        _reserve_revenue_share,
    ),
)
"""Statistics compared between simulated and real markets."""


def simulated_hours(result: SimResult) -> MarketHours:
    """Return the market hours of a simulation run.

    Parameters
    ----------
    result : SimResult
        Outcome of a simulation run.

    Returns
    -------
    MarketHours
    """
    inputs = result.inputs
    price = np.asarray(result.price_aud_per_mwh)
    plan = result.battery_plan
    reserve = inputs.raise_price_aud_per_mw_h * plan.raise_mw.sum(
        axis=1
    ) + inputs.lower_price_aud_per_mw_h * plan.lower_mw.sum(axis=1)
    return MarketHours(
        hour_of_day=_hour_of_day(inputs.timestamps),
        price_aud_per_mwh=price,
        curtailment_mw=np.asarray(result.curtailment_mw),
        wind_dispatch_mw=np.asarray(result.wind_dispatch_mw),
        solar_dispatch_mw=np.asarray(result.solar_dispatch_mw),
        import_mw=np.asarray(result.import_mw),
        export_mw=np.asarray(result.export_mw),
        import_limit_mw=np.asarray(inputs.import_limit_mw),
        export_limit_mw=np.asarray(inputs.export_limit_mw),
        battery_energy_revenue_aud=price * result.fleet_net_discharge_mw,
        battery_reserve_revenue_aud=reserve,
    )


def observed_hours(result: SimResult, hourly: pd.DataFrame) -> MarketHours:
    """Return the real market hours of the days a run was drawn from.

    Parameters
    ----------
    result : SimResult
        Simulation run, whose ``inputs.source_days`` name the days.
    hourly : pandas.DataFrame
        Processed hourly inputs indexed by hour start.

    Returns
    -------
    MarketHours
        Real hours in the order of the simulated hours.
    """
    inputs = result.inputs
    calendar_days = inputs.timestamps.astype("datetime64[D]")
    offsets = inputs.timestamps - calendar_days
    day_index = (calendar_days - calendar_days[0]).astype(int)
    days = inputs.source_days[day_index]
    stamps = pd.DatetimeIndex(days.astype("datetime64[h]") + offsets)
    real = hourly.loc[stamps]
    flow = real["link_import_mw"].to_numpy()
    price = real["price_aud_per_mwh"].to_numpy()
    curtailment = (
        real["wind_available_mw"]
        - real["wind_dispatch_mw"]
        + real["solar_available_mw"]
        - real["solar_dispatch_mw"]
    ).clip(lower=0.0)
    reserve = (
        real["raise_price_aud_per_mw_h"] * real["battery_raise_mw"]
        + real["lower_price_aud_per_mw_h"] * real["battery_lower_mw"]
    )
    net = real["battery_discharge_mw"] - real["battery_charge_mw"]
    return MarketHours(
        hour_of_day=_hour_of_day(inputs.timestamps),
        price_aud_per_mwh=price,
        curtailment_mw=curtailment.to_numpy(),
        wind_dispatch_mw=real["wind_dispatch_mw"].to_numpy(),
        solar_dispatch_mw=real["solar_dispatch_mw"].to_numpy(),
        import_mw=np.maximum(flow, 0.0),
        export_mw=np.maximum(-flow, 0.0),
        import_limit_mw=real["import_limit_mw"].to_numpy(),
        export_limit_mw=real["export_limit_mw"].to_numpy(),
        battery_energy_revenue_aud=price * net.to_numpy(),
        battery_reserve_revenue_aud=reserve.to_numpy(),
    )


def realism_table(
    results: Sequence[SimResult],
    hourly: pd.DataFrame,
    observed_cycles_per_day: float,
    statistics: Sequence[Statistic] = STATISTICS,
) -> pd.DataFrame:
    """Compare simulated statistics with real ones on the same days.

    Battery cycling is the exception: the real fleet grew during the
    data period, so the simulated fleet's cycling is compared with the
    real fleet's over the calibration window, which it is fitted to.

    Parameters
    ----------
    results : sequence of SimResult
        Simulation runs (replications) of one scenario.
    hourly : pandas.DataFrame
        Processed hourly inputs indexed by hour start.
    observed_cycles_per_day : float
        Real fleet's equivalent full cycles per day.
    statistics : sequence of Statistic, optional
        Statistics to compare.

    Returns
    -------
    pandas.DataFrame
        One row per statistic with ``statistic``, ``unit``,
        ``targeted``, ``observed`` and ``simulated`` (means over the
        runs) and ``simulated_sd`` (standard deviation over the runs).
    """
    simulated = [simulated_hours(result) for result in results]
    observed = [observed_hours(result, hourly) for result in results]
    rows = [
        _row(
            statistic.name,
            statistic.unit,
            statistic.targeted,
            np.array([statistic.compute(hours) for hours in observed]).mean(),
            np.array([statistic.compute(hours) for hours in simulated]),
        )
        for statistic in statistics
    ]
    rows.append(
        _row(
            "battery_cycles_per_day",
            "cycles per day",
            True,
            observed_cycles_per_day,
            np.array([_cycles_per_day(result) for result in results]),
        )
    )
    return pd.DataFrame(rows)


def _row(
    name: str, unit: str, targeted: bool, observed: float, sim: FloatArray
) -> dict[str, object]:
    """One row of the realism table."""
    return {
        "statistic": name,
        "unit": unit,
        "targeted": targeted,
        "observed": float(observed),
        "simulated": float(sim.mean()),
        "simulated_sd": float(sim.std(ddof=1)) if len(sim) > 1 else np.nan,
    }


def _cycles_per_day(result: SimResult) -> float:
    """Equivalent full cycles per day, regulation energy excluded."""
    plan = result.battery_plan
    energy = sum(battery.energy_mwh for battery in plan.batteries)
    discharged = (
        result.battery_discharge_mw.sum() - plan.regulation_discharge_mw.sum()
    )
    n_days = result.inputs.n_hours / 24
    return float(discharged / energy / n_days)


def price_profiles(
    results: Sequence[SimResult], hourly: pd.DataFrame
) -> pd.DataFrame:
    """Return the mean price by hour of the day, simulated and real.

    Parameters
    ----------
    results : sequence of SimResult
        Simulation runs of one scenario.
    hourly : pandas.DataFrame
        Processed hourly inputs indexed by hour start.

    Returns
    -------
    pandas.DataFrame
        Indexed by hour of the day, with ``observed`` and ``simulated``
        mean prices, AUD/MWh.
    """
    frames = []
    for result in results:
        for label, hours in (
            ("simulated", simulated_hours(result)),
            ("observed", observed_hours(result, hourly)),
        ):
            frames.append(
                pd.DataFrame(
                    {
                        "hour": hours.hour_of_day,
                        "price": hours.price_aud_per_mwh,
                        "source": label,
                    }
                )
            )
    profile: pd.DataFrame = (
        pd.concat(frames)
        .groupby(["hour", "source"])["price"]
        .mean()
        .unstack("source")[["observed", "simulated"]]
    )
    return profile


def _hour_of_day(timestamps: np.ndarray) -> np.ndarray:
    """Hour of the day of each timestamp."""
    hours: np.ndarray = (
        timestamps - timestamps.astype("datetime64[D]")
    ).astype(int)
    return hours
