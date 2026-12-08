"""Simulate the energy market hour by hour.

One run proceeds in three steps:

1. Build every participant's offers from the exogenous inputs: the
   calibrated thermal offer stack, wind and solar in two price steps,
   and the thermal fleet's must-run output.
2. Each battery plans its schedule. It takes prices as given and
   foresees perfectly the prices the market would clear at without
   any battery.
3. The batteries submit their planned quantities so that they are
   always accepted (charging bid at the price cap, discharging offered
   at the price floor), and the market is cleared hour by hour.

The result keeps every offer and bid that was submitted, so that the
same market can be cleared again without batteries.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from batsim.agents.optimiser import BatterySchedule, optimise_schedule
from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.inputs.synthetic import ExogenousInputs, generate_synthetic_inputs
from batsim.market.offers import (
    SOLAR,
    WIND,
    PriceSteps,
    battery_steps,
    combine,
    renewable_offers,
    thermal_offers,
)
from batsim.market.period import clear_hours
from batsim.outcomes import curtailment_mw, net_discharge_mw
from batsim.seeds import SeedBundle
from batsim.types import FloatArray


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
    offers, bids : tuple of PriceSteps
        All offers and bids submitted in each hour, batteries included.
    must_run_mw : float
        Thermal output that runs regardless of price, MW.
    battery_plan : BatteryOperation
        Charging and discharging the batteries planned.
    price_cap_aud_per_mwh : numpy.ndarray of float
        Market price cap in each hour, AUD/MWh.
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
    bids: tuple[PriceSteps, ...]
    must_run_mw: float
    battery_plan: BatteryOperation
    price_cap_aud_per_mwh: FloatArray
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
            self.price_cap_aud_per_mwh,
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
        return curtailment_mw(
            self.inputs.wind_available_mw,
            self.inputs.solar_available_mw,
            self.wind_dispatch_mw,
            self.solar_dispatch_mw,
        )

    @property
    def fleet_net_discharge_mw(self) -> FloatArray:
        """Discharging minus charging of all batteries together, MW."""
        return net_discharge_mw(
            self.battery_charge_mw, self.battery_discharge_mw
        )


def run_simulation(
    config: SimConfig, market: CalibratedMarket, seeds: SeedBundle
) -> SimResult:
    """Simulate the market with the configured battery fleet.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    seeds : SeedBundle
        Random streams of the replication.

    Returns
    -------
    SimResult
        Hourly prices, dispatch and the offers and bids submitted.
    """
    inputs = generate_synthetic_inputs(config, seeds.weather)
    offers = build_offers(config, market, inputs)
    must_run = market.thermal.must_run_mw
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
    config: SimConfig, market: CalibratedMarket, inputs: ExogenousInputs
) -> tuple[PriceSteps, ...]:
    """Return the offers of all non-battery participants for each hour.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    inputs : ExogenousInputs
        Hourly wind and solar availability.

    Returns
    -------
    tuple of PriceSteps
        One stack of thermal, wind and solar offers per hour.
    """
    thermal = thermal_offers(
        market.thermal.blocks, config.thermal_supply.offer_steps
    )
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
    """Clear the market in every hour, with the batteries' plan added.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration (price limits).
    inputs : ExogenousInputs
        Hourly demand and renewable availability.
    offers : sequence of PriceSteps
        Offers of all non-battery participants, one stack per hour.
    must_run_mw : float
        Thermal output that runs regardless of price, MW.
    battery_plan : BatteryOperation
        Charging and discharging the batteries submit.

    Returns
    -------
    SimResult
        Hourly outcome.
    """
    floor = config.market.price_floor_aud_per_mwh
    caps = config.market.price_cap_series(inputs.timestamps)
    names = battery_plan.names
    all_offers = []
    all_bids = []
    for hour, stack in enumerate(offers):
        battery_offers, battery_bids = battery_steps(
            names,
            battery_plan.charge_mw[hour],
            battery_plan.discharge_mw[hour],
            floor,
            float(caps[hour]),
        )
        all_offers.append(combine([stack, battery_offers]))
        all_bids.append(battery_bids)
    cleared = clear_hours(
        inputs.demand_mw, must_run_mw, all_offers, all_bids, floor, caps
    )
    renewables = cleared.offer_dispatch_by([WIND, SOLAR])
    discharge = cleared.offer_dispatch_by(names)
    total_offered = np.array([d.sum() for d in cleared.offer_dispatch_mw])
    thermal = (
        cleared.must_run_dispatch_mw
        + total_offered
        - renewables.sum(axis=1)
        - discharge.sum(axis=1)
    )
    return SimResult(
        inputs=inputs,
        offers=cleared.offers,
        bids=cleared.bids,
        must_run_mw=must_run_mw,
        battery_plan=battery_plan,
        price_cap_aud_per_mwh=caps,
        price_aud_per_mwh=cleared.price_aud_per_mwh,
        wind_dispatch_mw=renewables[:, 0],
        solar_dispatch_mw=renewables[:, 1],
        thermal_dispatch_mw=thermal,
        battery_charge_mw=cleared.bid_dispatch_by(names),
        battery_discharge_mw=discharge,
        unserved_demand_mw=cleared.unserved_demand_mw,
    )
