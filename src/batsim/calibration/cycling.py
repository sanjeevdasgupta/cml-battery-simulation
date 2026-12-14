"""Cost of cycling fitted to the real fleet's cycling.

Battery operators trade less than a model with a pure degradation
cost would suggest: they face warranty limits on cycling and have
reasons to keep energy in reserve. These are summarised in one
effective cost per MWh discharged, chosen so that the simulated fleet
cycles as often as the real fleet did.

Cycling is measured as equivalent full cycles per day: energy
discharged in a day divided by the energy capacity of the fleet
operating that day. For the real fleet, discharging is AEMO's dispatch
target, so energy delivered for frequency control is not counted,
consistent with the simulated batteries trading energy only.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from batsim.calibration.batteries import BIDIRECTIONAL
from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.data.prepare import BATTERY
from batsim.inputs.days import HOURS_PER_DAY, InputDays
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulation.run import run_simulation


def observed_cycles_per_day(
    hourly: pd.DataFrame, units: pd.DataFrame, start: str, end: str
) -> float:
    """Return the real fleet's mean equivalent full cycles per day.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs with ``battery_discharge_mw``.
    units : pandas.DataFrame
        Processed unit list with dispatch dates and storage capacity.
    start, end : str
        Period, ISO dates, end exclusive.
    """
    batteries = units.loc[
        (units["category"] == BATTERY)
        & (units["DISPATCHTYPE"] == BIDIRECTIONAL)
    ]
    period = hourly.loc[
        (hourly.index >= pd.Timestamp(start))
        & (hourly.index < pd.Timestamp(end)),
        "battery_discharge_mw",
    ]
    hours = pd.DatetimeIndex(period.index)
    discharged = period.groupby(hours.floor("D")).sum()
    day_start = pd.DatetimeIndex(discharged.index)
    day_end = day_start + pd.Timedelta(days=1)
    first = batteries["first_dispatch"].to_numpy()
    last = batteries["last_dispatch"].to_numpy()
    storage = batteries["storage_mwh"].to_numpy()
    operating = (first[None, :] < day_end.to_numpy()[:, None]) & (
        last[None, :] >= day_start.to_numpy()[:, None]
    )
    capacity = operating.astype(float) @ storage
    return float(np.mean(discharged.to_numpy() / capacity))


def simulated_cycles_per_day(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> float:
    """Return the simulated fleet's mean equivalent full cycles per day.

    Averages over ``config.cycling_calibration.n_periods`` simulated
    periods drawn with the calibration seed.
    """
    settings = config.cycling_calibration
    energy = sum(battery.energy_mwh for battery in market.batteries)
    cycles = []
    for period in range(settings.n_periods):
        seeds = SeedBundle.from_seed(replication_seed(settings.seed, period))
        result = run_simulation(config, market, days, seeds)
        n_days = result.inputs.n_hours / HOURS_PER_DAY
        # Energy delivered by regulation is not in AEMO's dispatch
        # targets, which the observed cycling is measured from.
        discharged = (
            result.battery_discharge_mw.sum()
            - result.battery_plan.regulation_discharge_mw.sum()
        )
        cycles.append(discharged / energy / n_days)
    return float(np.mean(cycles))


def with_cycling_cost(
    market: CalibratedMarket, cost_aud_per_mwh: float
) -> CalibratedMarket:
    """Return the market with every battery's cost of cycling replaced."""
    batteries = tuple(
        dataclasses.replace(
            battery, degradation_cost_aud_per_mwh=cost_aud_per_mwh
        )
        for battery in market.batteries
    )
    return dataclasses.replace(market, batteries=batteries)


def fit_cycling_cost(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    target_cycles_per_day: float,
    max_steps: int = 20,
) -> tuple[float, float]:
    """Find the cost of cycling at which simulated cycling hits the target.

    Simulated cycling falls as the cost rises, so the cost is found by
    bisection between zero and the configured maximum.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market; its batteries' cost of cycling is varied.
    days : InputDays
        Historical days the simulated periods are drawn from.
    target_cycles_per_day : float
        Observed cycling to match.
    max_steps : int, default 20
        Largest number of bisection steps.

    Returns
    -------
    cost : float
        Fitted cost of cycling, AUD per MWh discharged.
    cycles : float
        Simulated cycles per day at that cost.
    """
    settings = config.cycling_calibration
    low, high = 0.0, settings.max_degradation_cost_aud_per_mwh
    if (
        simulated_cycles_per_day(config, with_cycling_cost(market, high), days)
        > target_cycles_per_day
    ):
        raise ValueError("raise max_degradation_cost_aud_per_mwh")
    cost, cycles = high, 0.0
    for _ in range(max_steps):
        cost = (low + high) / 2.0
        cycles = simulated_cycles_per_day(
            config, with_cycling_cost(market, cost), days
        )
        if (
            abs(cycles - target_cycles_per_day)
            < settings.tolerance_cycles_per_day
        ):
            break
        if cycles > target_cycles_per_day:
            low = cost
        else:
            high = cost
    return cost, cycles
