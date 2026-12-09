"""Simulate the energy market hour by hour.

One run proceeds in three steps:

1. Draw the period's inputs from historical days, and build every
   participant's offers and bids from them: the calibrated thermal
   offer stack (shifted by price shocks and reduced by outages when
   those scenarios are on), wind and solar along their offer curves,
   imports and exports priced at the neighbour's price, and the
   thermal fleet's must-run output.
2. The batteries plan their schedules with perfect foresight of the
   period. By default they are in competitive equilibrium: each takes
   prices as given, but the prices are those the batteries' combined
   operation produces. As a sensitivity, each battery can instead plan
   against the prices the market would clear at without any battery.
3. The batteries submit their planned quantities as price takers
   (charging bid at the price cap, discharging offered at the price
   floor), and the market is cleared hour by hour. The plan is
   accepted in full except when the price falls to the floor (or rises
   to the cap), where it shares pro rata with other offers (or bids)
   at that price.

The result keeps every offer and bid that was submitted, so that the
same market can be cleared again without batteries.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from batsim.agents.battery import Battery
from batsim.agents.equilibrium import equilibrium_schedules
from batsim.agents.optimiser import BatterySchedule, optimise_schedule
from batsim.calibration.market import CalibratedMarket
from batsim.config import COMPETITIVE_EQUILIBRIUM, SimConfig
from batsim.inputs.days import ExogenousInputs, InputDays, draw_inputs
from batsim.inputs.outages import outage_share
from batsim.market.offers import (
    INTERCONNECTOR,
    SOLAR,
    WIND,
    PriceSteps,
    battery_steps,
    combine,
    interconnector_steps,
    renewable_offers,
    scaled,
    shifted,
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
    batteries : tuple of Battery
        The batteries, in the order of the columns below.
    charge_mw : numpy.ndarray of float
        Planned charging, MW, one row per hour and one column per
        battery.
    discharge_mw : numpy.ndarray of float
        Planned discharging, MW, same shape as ``charge_mw``.
    """

    batteries: tuple[Battery, ...]
    charge_mw: FloatArray
    discharge_mw: FloatArray

    @property
    def names(self) -> tuple[str, ...]:
        """Battery names, in column order."""
        return tuple(battery.name for battery in self.batteries)

    @classmethod
    def none(cls, n_hours: int) -> BatteryOperation:
        """Return an empty fleet, for runs without batteries."""
        return cls((), np.zeros((n_hours, 0)), np.zeros((n_hours, 0)))

    @classmethod
    def from_schedules(
        cls,
        batteries: Sequence[Battery],
        schedules: Sequence[BatterySchedule],
    ) -> BatteryOperation:
        """Collect individual schedules into one fleet plan."""
        return cls(
            batteries=tuple(batteries),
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
        Demand, wind and solar availability and the neighbour's price
        used in the run.
    offers, bids : tuple of PriceSteps
        All offers and bids submitted in each hour, batteries and the
        interconnector included.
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
    import_mw, export_mw : numpy.ndarray of float
        Imports from and exports to the neighbouring region, MW.
    unserved_demand_mw : numpy.ndarray of float
        Demand that could not be served, MW.
    rooftop_spill_mw : numpy.ndarray of float
        Rooftop solar surplus (negative demand) that could not be
        sold, MW.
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
    import_mw: FloatArray
    export_mw: FloatArray
    unserved_demand_mw: FloatArray
    rooftop_spill_mw: FloatArray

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
            self.import_mw,
            self.export_mw,
            self.unserved_demand_mw,
            self.rooftop_spill_mw,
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
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    seeds: SeedBundle,
) -> SimResult:
    """Simulate the market with the configured battery fleet.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    seeds : SeedBundle
        Random streams of the replication.

    Returns
    -------
    SimResult
        Hourly prices, dispatch and the offers and bids submitted.
    """
    inputs = draw_inputs(
        days,
        config.simulation.n_days,
        config.simulation.window_days,
        seeds.weather,
    )
    outaged = (
        outage_share(
            np.asarray(market.thermal_unit_capacities_mw),
            inputs.n_hours,
            config.outages,
            seeds.outages,
        )
        if config.outages.enabled
        else np.zeros(inputs.n_hours)
    )
    offers, bids = build_offers_and_bids(config, market, inputs, outaged)
    must_run = market.thermal.must_run_mw
    schedules = plan_batteries(config, market, inputs, offers, bids)
    plan = BatteryOperation.from_schedules(market.batteries, schedules)
    return clear_period(config, inputs, offers, bids, must_run, plan)


def plan_batteries(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
) -> list[BatterySchedule]:
    """Plan every battery's operation over the period.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; ``battery_optimiser.planning`` sets
        how batteries plan.
    market : CalibratedMarket
        Calibrated market components, including the batteries.
    inputs : ExogenousInputs
        Hourly inputs of the period.
    offers, bids : sequence of PriceSteps
        Offers and bids of all other participants, one stack per hour.

    Returns
    -------
    list of BatterySchedule
        One schedule per battery.
    """
    settings = config.battery_optimiser
    floor = config.market.price_floor_aud_per_mwh
    caps = config.market.price_cap_series(inputs.timestamps)
    must_run = market.thermal.must_run_mw
    if settings.planning == COMPETITIVE_EQUILIBRIUM:
        plan = equilibrium_schedules(
            market.batteries,
            inputs.demand_mw,
            must_run,
            offers,
            bids,
            floor,
            caps,
            settings,
        )
        return list(plan.schedules)
    without_batteries = clear_period(
        config,
        inputs,
        offers,
        bids,
        must_run,
        BatteryOperation.none(inputs.n_hours),
    )
    return [
        optimise_schedule(
            battery, without_batteries.price_aud_per_mwh, settings
        )
        for battery in market.batteries
    ]


def build_offers_and_bids(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    outage_share_by_hour: FloatArray,
) -> tuple[tuple[PriceSteps, ...], tuple[PriceSteps, ...]]:
    """Return the offers and bids of all non-battery participants.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.
    inputs : ExogenousInputs
        Hourly wind and solar availability and neighbour's price.
    outage_share_by_hour : numpy.ndarray of float
        Share of thermal capacity out of service in each hour; every
        thermal block loses that share of its capacity.

    Returns
    -------
    offers : tuple of PriceSteps
        Thermal, wind, solar and import offers, one stack per hour.
        With price shocks on, thermal offer prices are shifted by the
        hour's shock.
    bids : tuple of PriceSteps
        The export bid, one per hour.
    """
    thermal = thermal_offers(
        market.thermal.blocks, config.thermal_supply.offer_steps
    )
    floor = config.market.price_floor_aud_per_mwh
    caps = config.market.price_cap_series(inputs.timestamps)
    offers = []
    bids = []
    shocks = config.price_shocks
    for hour in range(inputs.n_hours):
        hour_thermal = (
            shifted(
                thermal,
                shocks.scale * float(inputs.price_shock_aud_per_mwh[hour]),
                floor,
                float(caps[hour]),
            )
            if shocks.enabled
            else thermal
        )
        hour_thermal = scaled(
            hour_thermal, 1.0 - float(outage_share_by_hour[hour])
        )
        imports, exports = interconnector_steps(
            market.interconnector,
            float(inputs.neighbour_price_aud_per_mwh[hour]),
            float(inputs.import_limit_mw[hour]),
            float(inputs.export_limit_mw[hour]),
            floor,
            float(caps[hour]),
        )
        renewables = renewable_offers(
            float(inputs.wind_available_mw[hour]),
            float(inputs.solar_available_mw[hour]),
            market.renewables.wind_prices_aud_per_mwh,
            market.renewables.solar_prices_aud_per_mwh,
            floor,
            float(caps[hour]),
        )
        offers.append(combine([hour_thermal, renewables, imports]))
        bids.append(exports)
    return tuple(offers), tuple(bids)


def clear_period(
    config: SimConfig,
    inputs: ExogenousInputs,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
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
    offers, bids : sequence of PriceSteps
        Offers and bids of all non-battery participants, one stack per
        hour.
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
    for hour, (stack, bid_stack) in enumerate(zip(offers, bids, strict=True)):
        battery_offers, battery_bids = battery_steps(
            names,
            battery_plan.charge_mw[hour],
            battery_plan.discharge_mw[hour],
            floor,
            float(caps[hour]),
        )
        all_offers.append(combine([stack, battery_offers]))
        all_bids.append(combine([bid_stack, battery_bids]))
    cleared = clear_hours(
        inputs.demand_mw, must_run_mw, all_offers, all_bids, floor, caps
    )
    renewables = cleared.offer_dispatch_by([WIND, SOLAR])
    discharge = cleared.offer_dispatch_by(names)
    imports = cleared.offer_dispatch_by([INTERCONNECTOR])[:, 0]
    exports = cleared.bid_dispatch_by([INTERCONNECTOR])[:, 0]
    total_offered = np.array([d.sum() for d in cleared.offer_dispatch_mw])
    thermal = (
        cleared.must_run_dispatch_mw
        + total_offered
        - renewables.sum(axis=1)
        - discharge.sum(axis=1)
        - imports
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
        import_mw=imports,
        export_mw=exports,
        unserved_demand_mw=cleared.unserved_demand_mw,
        rooftop_spill_mw=cleared.rooftop_spill_mw,
    )
