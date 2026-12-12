"""Simulate the energy market hour by hour.

One run proceeds in three steps:

1. Draw the period's inputs from historical days, and build every
   participant's offers and bids from them: the calibrated thermal
   offer stack (moved with forecast residual demand, shifted by price
   shocks and reduced by outages when those scenarios are on), wind
   and solar along their offer curves, imports and exports priced at
   the neighbour's price, and the thermal fleet's must-run output.
2. The batteries plan their schedules day by day on a rolling
   horizon, with perfect foresight or, in scenario S4, on forecasts
   of demand and wind and solar availability. By default they are in
   competitive equilibrium: each takes prices as given, but the prices
   are those the batteries' combined operation produces. As a
   sensitivity, each battery can instead plan against the prices the
   market would clear at without any battery. When thermal offers
   respond to forecast residual demand (scenario S2), firms anticipate
   the batteries' plan: plans and thermal offers are updated in turn
   until the thermal offers no longer change.
3. The batteries submit their planned quantities as price takers
   (charging bid at the price cap, discharging offered at the price
   floor), and the market is cleared hour by hour. The plan is
   accepted in full except when the price falls to the floor (or rises
   to the cap), where it shares pro rata with other offers (or bids)
   at that price.

The result keeps every offer and bid that was submitted, so that the
same market can be cleared again without batteries (short run), and
the thermal outages, so that the market can be simulated again
without batteries and with thermal offers responding (long run).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

import numpy as np

from batsim.agents.battery import Battery
from batsim.agents.equilibrium import ReserveMarket, equilibrium_schedules
from batsim.agents.optimiser import (
    BatterySchedule,
    concatenated,
    optimise_schedule,
)
from batsim.calibration.market import CalibratedMarket
from batsim.calibration.offer_response import forecast_residual_demand_mw
from batsim.config import COMPETITIVE_EQUILIBRIUM, SimConfig
from batsim.inputs.days import (
    ExogenousInputs,
    InputDays,
    as_forecast,
    draw_inputs,
)
from batsim.inputs.outages import outage_share
from batsim.market.offers import (
    INTERCONNECTOR,
    SOLAR,
    WIND,
    PriceSteps,
    battery_steps,
    combine,
    interconnector_steps,
    moved_horizontally,
    renewable_offers,
    scaled,
    shifted,
    thermal_offers,
)
from batsim.market.period import clear_hours
from batsim.outcomes import curtailment_mw, net_discharge_mw
from batsim.seeds import SeedBundle
from batsim.types import BoolArray, FloatArray

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ThermalConditions:
    """Hourly changes to the calibrated thermal offer stack.

    Attributes
    ----------
    outage_share : numpy.ndarray of float
        Share of thermal capacity out of service in each hour; every
        offer loses that share of its quantity.
    shift_mw : numpy.ndarray of float
        Horizontal shift of the stack in each hour, MW, from the offer
        response to forecast residual demand (scenario S2).
    """

    outage_share: FloatArray
    shift_mw: FloatArray

    @classmethod
    def none(cls, n_hours: int) -> ThermalConditions:
        """Return no outages and no shifts."""
        return cls(np.zeros(n_hours), np.zeros(n_hours))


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
    raise_mw, lower_mw : numpy.ndarray of float
        Capacity reserved to raise and to lower output, MW, same
        shape.
    regulation_discharge_mw, regulation_charge_mw : numpy.ndarray
        Energy delivered and absorbed when regulation is called on,
        MW, same shape; submitted to the energy market with the plan.
    """

    batteries: tuple[Battery, ...]
    charge_mw: FloatArray
    discharge_mw: FloatArray
    raise_mw: FloatArray
    lower_mw: FloatArray
    regulation_discharge_mw: FloatArray
    regulation_charge_mw: FloatArray

    @property
    def names(self) -> tuple[str, ...]:
        """Battery names, in column order."""
        return tuple(battery.name for battery in self.batteries)

    @property
    def fleet_net_output_mw(self) -> FloatArray:
        """Fleet discharging minus charging, regulation included, MW."""
        net: FloatArray = (
            self.discharge_mw
            + self.regulation_discharge_mw
            - self.charge_mw
            - self.regulation_charge_mw
        ).sum(axis=1)
        return net

    def without(self, name: str) -> BatteryOperation:
        """Return the plan of every battery except ``name``."""
        if name not in self.names:
            raise ValueError(f"no battery named {name!r}")
        keep = np.array([other != name for other in self.names])
        return BatteryOperation(
            batteries=tuple(
                battery for battery in self.batteries if battery.name != name
            ),
            charge_mw=self.charge_mw[:, keep],
            discharge_mw=self.discharge_mw[:, keep],
            raise_mw=self.raise_mw[:, keep],
            lower_mw=self.lower_mw[:, keep],
            regulation_discharge_mw=self.regulation_discharge_mw[:, keep],
            regulation_charge_mw=self.regulation_charge_mw[:, keep],
        )

    def scaled(self, factor: float) -> BatteryOperation:
        """Return every battery's plan multiplied by ``factor``.

        Capacities are kept: the plan of a proportionally larger (or
        smaller) fleet that operates exactly like this one.
        """
        if factor < 0:
            raise ValueError("factor must be non-negative")
        return dataclasses.replace(
            self,
            charge_mw=self.charge_mw * factor,
            discharge_mw=self.discharge_mw * factor,
            raise_mw=self.raise_mw * factor,
            lower_mw=self.lower_mw * factor,
            regulation_discharge_mw=self.regulation_discharge_mw * factor,
            regulation_charge_mw=self.regulation_charge_mw * factor,
        )

    @classmethod
    def none(cls, n_hours: int) -> BatteryOperation:
        """Return an empty fleet, for runs without batteries."""
        empty = np.zeros((n_hours, 0))
        return cls((), empty, empty, empty, empty, empty, empty)

    @classmethod
    def from_schedules(
        cls,
        batteries: Sequence[Battery],
        schedules: Sequence[BatterySchedule],
        reserves: ReserveMarket | None,
    ) -> BatteryOperation:
        """Collect individual schedules into one fleet plan."""
        raise_mw = np.column_stack([s.raise_mw for s in schedules])
        lower_mw = np.column_stack([s.lower_mw for s in schedules])
        if reserves is None:
            raise_share = lower_share = np.zeros((len(raise_mw), 1))
        else:
            raise_share = reserves.raise_delivery_share[:, None]
            lower_share = reserves.lower_delivery_share[:, None]
        return cls(
            batteries=tuple(batteries),
            charge_mw=np.column_stack([s.charge_mw for s in schedules]),
            discharge_mw=np.column_stack([s.discharge_mw for s in schedules]),
            raise_mw=raise_mw,
            lower_mw=lower_mw,
            regulation_discharge_mw=raise_share * raise_mw,
            regulation_charge_mw=lower_share * lower_mw,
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
    thermal : ThermalConditions
        Outages and shifts applied to the thermal offer stack.
    fleet_available : numpy.ndarray of bool
        Hours in which the fleet was allowed to operate.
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
    thermal: ThermalConditions
    fleet_available: BoolArray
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
            self.fleet_available,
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
    fleet_available: BoolArray | None = None,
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
    fleet_available : numpy.ndarray of bool, optional
        Hours in which the battery fleet may operate, as in a
        switchback experiment; by default every hour.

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
    available = (
        np.ones(inputs.n_hours, dtype=bool)
        if fleet_available is None
        else np.asarray(fleet_available, dtype=bool)
    )
    if len(available) != inputs.n_hours:
        raise ValueError("fleet_available needs one entry per hour")
    response = config.offer_response
    residual = forecast_residual_demand_mw(inputs)
    shift = (
        market.offer_response.shift_mw(residual)
        if response.enabled
        else np.zeros(inputs.n_hours)
    )
    for _ in range(response.max_iterations):
        thermal = ThermalConditions(outaged, shift)
        offers, bids = build_offers_and_bids(config, market, inputs, thermal)
        plan = _battery_plan(
            config, market, inputs, thermal, offers, bids, available
        )
        if not response.enabled:
            break
        anticipated = market.offer_response.shift_mw(
            residual - plan.fleet_net_output_mw
        )
        if np.array_equal(anticipated, shift):
            break
        shift = anticipated
    else:
        logger.warning(
            "thermal offers and battery plans did not settle within %d rounds",
            response.max_iterations,
        )
    return clear_period(
        config,
        inputs,
        offers,
        bids,
        market.thermal.must_run_mw,
        plan,
        thermal,
        available,
    )


def _battery_plan(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    thermal: ThermalConditions,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    available: BoolArray,
) -> BatteryOperation:
    """Plan the fleet on forecasts, or on actuals with perfect foresight."""
    reserves = reserve_market(config, inputs)
    if config.forecast_errors.scale > 0:
        foreseen = as_forecast(inputs, config.forecast_errors.scale)
        planning_offers, planning_bids = build_offers_and_bids(
            config, market, foreseen, thermal
        )
        schedules = plan_batteries(
            config,
            market,
            foreseen,
            planning_offers,
            planning_bids,
            available,
        )
    else:
        schedules = plan_batteries(
            config, market, inputs, offers, bids, available
        )
    return BatteryOperation.from_schedules(
        market.batteries, schedules, reserves
    )


def reserve_market(
    config: SimConfig, inputs: ExogenousInputs
) -> ReserveMarket | None:
    """Return the reserve market of the period, or None without reserves.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; ``reserves`` sets whether batteries
        sell reserves and how regulation delivers energy.
    inputs : ExogenousInputs
        Hourly reserve prices, limits and regulation shares.

    Returns
    -------
    ReserveMarket or None
    """
    settings = config.reserves
    if not settings.enabled:
        return None
    return ReserveMarket(
        raise_price_aud_per_mw_h=np.asarray(inputs.raise_price_aud_per_mw_h),
        lower_price_aud_per_mw_h=np.asarray(inputs.lower_price_aud_per_mw_h),
        raise_limit_mw=np.asarray(inputs.raise_limit_mw),
        lower_limit_mw=np.asarray(inputs.lower_limit_mw),
        raise_delivery_share=settings.raise_deployment_share
        * np.asarray(inputs.raise_regulation_share),
        lower_delivery_share=settings.lower_deployment_share
        * np.asarray(inputs.lower_regulation_share),
        backing_hours=settings.backing_hours,
    )


def plan_batteries(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    available: BoolArray | None = None,
) -> list[BatterySchedule]:
    """Plan every battery's operation over the period, day by day.

    The batteries plan on a rolling horizon: at the start of each day
    they plan the next ``battery_optimiser.horizon_hours`` hours, carry
    out the first ``commit_hours`` of that plan, and plan again from
    the state of charge reached. At the end of each horizon, every
    battery must be at least as full as its initial share of capacity.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; ``battery_optimiser`` sets how
        batteries plan and over how many hours.
    market : CalibratedMarket
        Calibrated market components, including the batteries.
    inputs : ExogenousInputs
        Hourly inputs of the period, as the batteries foresee them.
    offers, bids : sequence of PriceSteps
        Offers and bids of all other participants, one stack per hour.
    available : numpy.ndarray of bool, optional
        Hours in which the batteries may operate; by default all.

    Returns
    -------
    list of BatterySchedule
        One schedule per battery over the whole period.
    """
    settings = config.battery_optimiser
    n_hours = inputs.n_hours
    if available is None:
        available = np.ones(n_hours, dtype=bool)
    soc = [
        battery.initial_soc_share * battery.energy_mwh
        for battery in market.batteries
    ]
    parts: list[list[BatterySchedule]] = []
    for start in range(0, n_hours, settings.commit_hours):
        stop = min(start + settings.horizon_hours, n_hours)
        window = _plan_window(
            config,
            market,
            inputs.hours(start, stop),
            offers[start:stop],
            bids[start:stop],
            soc,
            available[start:stop],
        )
        committed = [
            schedule.first_hours(min(settings.commit_hours, n_hours - start))
            for schedule in window
        ]
        soc = [float(schedule.soc_mwh[-1]) for schedule in committed]
        parts.append(committed)
    return [
        concatenated([part[number] for part in parts])
        for number in range(len(market.batteries))
    ]


def _plan_window(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    initial_soc_mwh: Sequence[float],
    available: BoolArray,
) -> list[BatterySchedule]:
    """Plan every battery over one horizon from the given charge."""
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
            reserve_market(config, inputs),
            initial_soc_mwh,
            available,
        )
        return list(plan.schedules)
    without_batteries = clear_period(
        config,
        inputs,
        offers,
        bids,
        must_run,
        BatteryOperation.none(inputs.n_hours),
        ThermalConditions.none(inputs.n_hours),
    )
    return [
        optimise_schedule(
            battery,
            without_batteries.price_aud_per_mwh,
            settings,
            initial_soc_mwh=soc,
            available=available,
        )
        for battery, soc in zip(market.batteries, initial_soc_mwh, strict=True)
    ]


def build_offers_and_bids(
    config: SimConfig,
    market: CalibratedMarket,
    inputs: ExogenousInputs,
    thermal: ThermalConditions,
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
    thermal : ThermalConditions
        Hourly shift of the thermal stack and share of it out of
        service.

    Returns
    -------
    offers : tuple of PriceSteps
        Thermal, wind, solar and import offers, one stack per hour.
        The thermal stack is moved horizontally by the hour's shift,
        its prices are moved by the hour's price shock (if on), and
        its quantities are reduced by the hour's outages.
    bids : tuple of PriceSteps
        The export bid, one per hour.
    """
    stack = thermal_offers(
        market.thermal.blocks, config.thermal_supply.offer_steps
    )
    floor = config.market.price_floor_aud_per_mwh
    caps = config.market.price_cap_series(inputs.timestamps)
    offers = []
    bids = []
    shocks = config.price_shocks
    for hour in range(inputs.n_hours):
        hour_thermal = moved_horizontally(stack, float(thermal.shift_mw[hour]))
        hour_thermal = (
            shifted(
                hour_thermal,
                shocks.scale * float(inputs.price_shock_aud_per_mwh[hour]),
                floor,
                float(caps[hour]),
            )
            if shocks.enabled
            else hour_thermal
        )
        hour_thermal = scaled(
            hour_thermal, 1.0 - float(thermal.outage_share[hour])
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
    thermal: ThermalConditions,
    fleet_available: BoolArray | None = None,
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
    thermal : ThermalConditions
        Outages and shifts already applied to the thermal offers,
        recorded with the result.
    fleet_available : numpy.ndarray of bool, optional
        Hours in which the fleet was allowed to operate, recorded with
        the result; by default every hour.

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
            battery_plan.charge_mw[hour]
            + battery_plan.regulation_charge_mw[hour],
            battery_plan.discharge_mw[hour]
            + battery_plan.regulation_discharge_mw[hour],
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
    thermal_dispatch = (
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
        thermal=thermal,
        fleet_available=(
            np.ones(inputs.n_hours, dtype=bool)
            if fleet_available is None
            else np.asarray(fleet_available, dtype=bool)
        ),
        battery_plan=battery_plan,
        price_cap_aud_per_mwh=caps,
        price_aud_per_mwh=cleared.price_aud_per_mwh,
        wind_dispatch_mw=renewables[:, 0],
        solar_dispatch_mw=renewables[:, 1],
        thermal_dispatch_mw=thermal_dispatch,
        battery_charge_mw=cleared.bid_dispatch_by(names),
        battery_discharge_mw=discharge,
        import_mw=imports,
        export_mw=exports,
        unserved_demand_mw=cleared.unserved_demand_mw,
        rooftop_spill_mw=cleared.rooftop_spill_mw,
    )
