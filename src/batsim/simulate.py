"""Simulate the energy market hour by hour.

One run proceeds in three steps:

1. Build every participant's offers from the exogenous inputs:
   thermal blocks at cost, wind and solar in two price steps, and the
   thermal fleet's must-run output.
2. Each battery plans its schedule. It takes prices as given and
   foresees perfectly the prices the market would clear at without
   any battery.
3. The batteries submit their planned quantities so that they are
   always accepted (charging bid at the price cap, discharging offered
   at the price floor), and the market is cleared hour by hour.

All non-battery offers are kept with the result, so that the same
market can be cleared again without batteries (see
``batsim.counterfactuals``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from batsim.agents.optimiser import BatterySchedule, optimise_schedule
from batsim.config import SimConfig
from batsim.inputs.synthetic import ExogenousInputs, generate_synthetic_inputs
from batsim.market.clearing import clear_market
from batsim.market.offers import (
    SOLAR,
    WIND,
    PriceSteps,
    combine,
    must_run_output_mw,
    renewable_offers,
    thermal_offers,
)
from batsim.seeds import SeedBundle

FloatArray = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class BatteryOperation:
    """Planned operation of the battery fleet.

    Attributes
    ----------
    names : tuple of str
        Battery names, in the order of the columns below.
    charge_mw : numpy.ndarray of float
        Planned charging, MW, one row per hour and one column per
        battery.
    discharge_mw : numpy.ndarray of float
        Planned discharging, MW, same shape as ``charge_mw``.
    """

    names: tuple[str, ...]
    charge_mw: FloatArray
    discharge_mw: FloatArray

    @classmethod
    def none(cls, n_hours: int) -> BatteryOperation:
        """Return an empty fleet, for runs without batteries."""
        return cls((), np.zeros((n_hours, 0)), np.zeros((n_hours, 0)))

    @classmethod
    def from_schedules(
        cls, names: Sequence[str], schedules: Sequence[BatterySchedule]
    ) -> BatteryOperation:
        """Collect individual schedules into one fleet plan."""
        return cls(
            names=tuple(names),
            charge_mw=np.column_stack([s.charge_mw for s in schedules]),
            discharge_mw=np.column_stack([s.discharge_mw for s in schedules]),
        )


@dataclasses.dataclass(frozen=True)
class SimResult:
    """Hourly outcome of one simulation run.

    Arrays have one entry (or row) per hour.

    Attributes
    ----------
    inputs : ExogenousInputs
        Demand, wind and solar availability used in the run.
    offers : tuple of PriceSteps
        Offers of all participants other than batteries, one stack per
        hour.
    must_run_mw : float
        Thermal output that runs regardless of price, MW.
    battery_plan : BatteryOperation
        Charging and discharging the batteries submitted.
    price_aud_per_mwh : numpy.ndarray of float
        Market clearing price, AUD/MWh.
    wind_dispatch_mw, solar_dispatch_mw : numpy.ndarray of float
        Dispatched wind and solar output, MW.
    thermal_dispatch_mw : numpy.ndarray of float
        Dispatched thermal output including must-run output, MW.
    battery_charge_mw, battery_discharge_mw : numpy.ndarray of float
        Dispatched charging and discharging, MW, one column per
        battery.
    unserved_demand_mw : numpy.ndarray of float
        Demand that could not be served, MW.
    """

    inputs: ExogenousInputs
    offers: tuple[PriceSteps, ...]
    must_run_mw: float
    battery_plan: BatteryOperation
    price_aud_per_mwh: FloatArray
    wind_dispatch_mw: FloatArray
    solar_dispatch_mw: FloatArray
    thermal_dispatch_mw: FloatArray
    battery_charge_mw: FloatArray
    battery_discharge_mw: FloatArray
    unserved_demand_mw: FloatArray

    def __post_init__(self) -> None:
        """Make the result arrays read-only."""
        for values in (
            self.price_aud_per_mwh,
            self.wind_dispatch_mw,
            self.solar_dispatch_mw,
            self.thermal_dispatch_mw,
            self.battery_charge_mw,
            self.battery_discharge_mw,
            self.unserved_demand_mw,
        ):
            values.flags.writeable = False

    @property
    def curtailment_mw(self) -> FloatArray:
        """Available wind and solar output that was not dispatched, MW."""
        curtailment: FloatArray = (
            self.inputs.wind_available_mw
            + self.inputs.solar_available_mw
            - self.wind_dispatch_mw
            - self.solar_dispatch_mw
        )
        return curtailment

    @property
    def fleet_net_discharge_mw(self) -> FloatArray:
        """Discharging minus charging of all batteries together, MW."""
        net: FloatArray = self.battery_discharge_mw.sum(
            axis=1
        ) - self.battery_charge_mw.sum(axis=1)
        return net


def run_simulation(config: SimConfig, seeds: SeedBundle) -> SimResult:
    """Simulate the market with the configured battery fleet.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    seeds : SeedBundle
        Random streams of the replication.

    Returns
    -------
    SimResult
        Hourly prices, dispatch and the offers used.
    """
    inputs = generate_synthetic_inputs(config, seeds.weather)
    offers = build_offers(config, inputs)
    must_run = must_run_output_mw(config.thermal_blocks)
    without_batteries = clear_period(
        config, inputs, offers, must_run, BatteryOperation.none(len(offers))
    )
    schedules = [
        optimise_schedule(
            battery,
            without_batteries.price_aud_per_mwh,
            config.battery_optimiser,
        )
        for battery in config.batteries
    ]
    plan = BatteryOperation.from_schedules(
        [battery.name for battery in config.batteries], schedules
    )
    return clear_period(config, inputs, offers, must_run, plan)


def build_offers(
    config: SimConfig, inputs: ExogenousInputs
) -> tuple[PriceSteps, ...]:
    """Return the offers of all non-battery participants for each hour.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    inputs : ExogenousInputs
        Hourly wind and solar availability.

    Returns
    -------
    tuple of PriceSteps
        One stack of thermal, wind and solar offers per hour.
    """
    thermal = thermal_offers(config.thermal_blocks, config.thermal_offer_steps)
    floor = config.market.price_floor_aud_per_mwh
    return tuple(
        combine(
            [
                thermal,
                renewable_offers(wind, solar, config.renewables, floor),
            ]
        )
        for wind, solar in zip(
            inputs.wind_available_mw, inputs.solar_available_mw, strict=True
        )
    )


def clear_period(
    config: SimConfig,
    inputs: ExogenousInputs,
    offers: Sequence[PriceSteps],
    must_run_mw: float,
    battery_plan: BatteryOperation,
) -> SimResult:
    """Clear the market in every hour of the period.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration (price limits).
    inputs : ExogenousInputs
        Hourly demand and renewable availability.
    offers : sequence of PriceSteps
        Non-battery offers, one stack per hour.
    must_run_mw : float
        Thermal output that runs regardless of price, MW.
    battery_plan : BatteryOperation
        Charging and discharging the batteries submit. Charging is bid
        at the price cap and discharging offered at the price floor.

    Returns
    -------
    SimResult
        Hourly outcome.
    """
    n_hours = inputs.n_hours
    if len(offers) != n_hours:
        raise ValueError("need one offer stack per hour")
    floor = config.market.price_floor_aud_per_mwh
    caps = config.market.price_cap_series(inputs.timestamps)
    n_batteries = len(battery_plan.names)
    price = np.empty(n_hours)
    wind = np.empty(n_hours)
    solar = np.empty(n_hours)
    thermal = np.empty(n_hours)
    unserved = np.empty(n_hours)
    charge = np.empty((n_hours, n_batteries))
    discharge = np.empty((n_hours, n_batteries))
    names = np.array(battery_plan.names, dtype=np.str_)

    for hour in range(n_hours):
        cap = float(caps[hour])
        battery_offers = PriceSteps(
            np.full(n_batteries, floor),
            battery_plan.discharge_mw[hour],
            names,
        )
        battery_bids = PriceSteps(
            np.full(n_batteries, cap), battery_plan.charge_mw[hour], names
        )
        all_offers = combine([offers[hour], battery_offers])
        result = clear_market(
            float(inputs.demand_mw[hour]),
            must_run_mw,
            all_offers,
            battery_bids,
            floor,
            cap,
        )
        dispatch = result.offer_dispatch_mw
        owners = all_offers.owners
        is_battery = np.isin(owners, names)
        price[hour] = result.price_aud_per_mwh
        wind[hour] = dispatch[owners == WIND].sum()
        solar[hour] = dispatch[owners == SOLAR].sum()
        thermal[hour] = (
            result.must_run_dispatch_mw
            + dispatch[
                ~is_battery & (owners != WIND) & (owners != SOLAR)
            ].sum()
        )
        unserved[hour] = result.unserved_demand_mw
        discharge[hour] = dispatch[is_battery]
        charge[hour] = result.bid_dispatch_mw

    return SimResult(
        inputs=inputs,
        offers=tuple(offers),
        must_run_mw=must_run_mw,
        battery_plan=battery_plan,
        price_aud_per_mwh=price,
        wind_dispatch_mw=wind,
        solar_dispatch_mw=solar,
        thermal_dispatch_mw=thermal,
        battery_charge_mw=charge,
        battery_discharge_mw=discharge,
        unserved_demand_mw=unserved,
    )
