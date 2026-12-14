"""Information firewall between the simulation and the estimators.

The estimators may only use what an analyst of the real market could
observe. In the NEM this includes prices (also in the neighbouring
region), demand, interconnector flows, per-unit output (including each
battery's charging and discharging), wind and solar availability,
installed capacity and the offers every participant submitted. It
excludes anything internal to the simulation: the batteries' plans
and price expectations, random seeds, the historical days the inputs
were drawn from, and every counterfactual outcome.

``observe`` is the only route from a simulation result to the
estimators. Everything it returns is a read-only copy.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

from batsim.config import SimConfig
from batsim.market.offers import PriceSteps
from batsim.outcomes import MarketPath, curtailment_mw, net_discharge_mw
from batsim.simulation.run import SimResult
from batsim.types import BoolArray, FloatArray


@dataclasses.dataclass(frozen=True)
class AnalystData:
    """Everything an analyst observes about one simulated period.

    Hourly arrays have one entry (or row) per hour.

    Attributes
    ----------
    timestamps : numpy.ndarray of datetime64[h]
        Start of each hour, NEM time.
    price_aud_per_mwh : numpy.ndarray of float
        Market clearing price, AUD/MWh.
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.
    price_cap_aud_per_mwh : numpy.ndarray of float
        Market price cap in each hour, AUD/MWh.
    demand_mw : numpy.ndarray of float
        Demand, MW.
    neighbour_price_aud_per_mwh : numpy.ndarray of float
        Price in the neighbouring region, AUD/MWh.
    import_mw, export_mw : numpy.ndarray of float
        Imports from and exports to the neighbouring region, MW.
    import_limit_mw, export_limit_mw : numpy.ndarray of float
        Interconnector limits on imports and exports, MW (published
        by AEMO).
    wind_available_mw, solar_available_mw : numpy.ndarray of float
        Wind and solar output that could have been generated, MW.
    forecast_demand_mw, forecast_wind_available_mw,
    forecast_solar_available_mw : numpy.ndarray of float
        AEMO's day-ahead forecasts of demand and of wind and solar
        availability, MW (published).
    wind_dispatch_mw, solar_dispatch_mw : numpy.ndarray of float
        Dispatched wind and solar output, MW.
    thermal_dispatch_mw : numpy.ndarray of float
        Dispatched thermal output, MW.
    thermal_committed_mw : numpy.ndarray of float
        Registered capacity of thermal units generating, MW, as built
        from published unit output.
    must_run_mw : float
        Thermal output that runs regardless of price, MW.
    fleet_available : numpy.ndarray of bool
        Hours in which the fleet was allowed to operate: every hour,
        except in a switchback experiment, whose assignment the
        experimenter knows.
    battery_names : tuple of str
        Battery names, in the order of the battery columns.
    battery_power_mw, battery_energy_mwh : numpy.ndarray of float
        Installed power and energy capacity of each battery.
    battery_charge_mw, battery_discharge_mw : numpy.ndarray of float
        Charging and discharging of each battery, MW, one column per
        battery, including energy delivered by regulation.
    raise_price_aud_per_mw_h, lower_price_aud_per_mw_h : numpy.ndarray
        Prices of reserve capacity to raise and to lower, AUD/MW/h.
    battery_raise_mw, battery_lower_mw : numpy.ndarray of float
        Capacity each battery reserved to raise and to lower, MW, one
        column per battery; zero when reserves are not modelled.
    offers : tuple of PriceSteps
        All offers to sell submitted in each hour, batteries included.
    bids : tuple of PriceSteps
        All bids to buy submitted in each hour (battery charging and
        exports).
    """

    timestamps: npt.NDArray[np.datetime64]
    price_aud_per_mwh: FloatArray
    price_floor_aud_per_mwh: float
    price_cap_aud_per_mwh: FloatArray
    demand_mw: FloatArray
    neighbour_price_aud_per_mwh: FloatArray
    import_mw: FloatArray
    export_mw: FloatArray
    import_limit_mw: FloatArray
    export_limit_mw: FloatArray
    wind_available_mw: FloatArray
    solar_available_mw: FloatArray
    forecast_demand_mw: FloatArray
    forecast_wind_available_mw: FloatArray
    forecast_solar_available_mw: FloatArray
    wind_dispatch_mw: FloatArray
    solar_dispatch_mw: FloatArray
    thermal_dispatch_mw: FloatArray
    thermal_committed_mw: FloatArray
    must_run_mw: float
    fleet_available: BoolArray
    battery_names: tuple[str, ...]
    battery_power_mw: FloatArray
    battery_energy_mwh: FloatArray
    battery_charge_mw: FloatArray
    battery_discharge_mw: FloatArray
    raise_price_aud_per_mw_h: FloatArray
    lower_price_aud_per_mw_h: FloatArray
    battery_raise_mw: FloatArray
    battery_lower_mw: FloatArray
    offers: tuple[PriceSteps, ...]
    bids: tuple[PriceSteps, ...]

    @property
    def n_hours(self) -> int:
        """Number of hours covered."""
        return len(self.timestamps)

    @property
    def curtailment_mw(self) -> FloatArray:
        """Available wind and solar output that was not dispatched, MW."""
        return curtailment_mw(
            self.wind_available_mw,
            self.solar_available_mw,
            self.wind_dispatch_mw,
            self.solar_dispatch_mw,
        )

    @property
    def path(self) -> MarketPath:
        """Observed hourly quantities the outcomes are computed from."""
        return MarketPath(
            self.timestamps,
            self.price_aud_per_mwh,
            self.wind_available_mw,
            self.solar_available_mw,
            self.wind_dispatch_mw,
            self.solar_dispatch_mw,
        )

    @property
    def fleet_net_discharge_mw(self) -> FloatArray:
        """Discharging minus charging of all batteries together, MW."""
        return net_discharge_mw(
            self.battery_charge_mw, self.battery_discharge_mw
        )


def market_path(result: SimResult) -> MarketPath:
    """Return the hourly quantities of a run the outcomes need.

    Parameters
    ----------
    result : SimResult
        Outcome of a simulation run.

    Returns
    -------
    MarketPath
        Price and wind and solar output available and dispatched.
    """
    inputs = result.inputs
    return MarketPath(
        inputs.timestamps,
        result.price_aud_per_mwh,
        inputs.wind_available_mw,
        inputs.solar_available_mw,
        result.wind_dispatch_mw,
        result.solar_dispatch_mw,
    )


def observe(result: SimResult, config: SimConfig) -> AnalystData:
    """Return the observable part of a simulation result.

    Parameters
    ----------
    result : SimResult
        Outcome of a simulation run.
    config : SimConfig
        Configuration of the run, for the price floor.

    Returns
    -------
    AnalystData
        Read-only copies of the observable data.
    """
    inputs = result.inputs
    batteries = result.battery_plan.batteries
    names = result.battery_plan.names
    return AnalystData(
        timestamps=_frozen(inputs.timestamps),
        price_aud_per_mwh=_frozen(result.price_aud_per_mwh),
        price_floor_aud_per_mwh=config.market.price_floor_aud_per_mwh,
        price_cap_aud_per_mwh=_frozen(result.price_cap_aud_per_mwh),
        demand_mw=_frozen(inputs.demand_mw),
        neighbour_price_aud_per_mwh=_frozen(
            inputs.neighbour_price_aud_per_mwh
        ),
        import_mw=_frozen(result.import_mw),
        export_mw=_frozen(result.export_mw),
        import_limit_mw=_frozen(inputs.import_limit_mw),
        export_limit_mw=_frozen(inputs.export_limit_mw),
        wind_available_mw=_frozen(inputs.wind_available_mw),
        solar_available_mw=_frozen(inputs.solar_available_mw),
        forecast_demand_mw=_frozen(inputs.forecast_demand_mw),
        forecast_wind_available_mw=_frozen(inputs.forecast_wind_available_mw),
        forecast_solar_available_mw=_frozen(
            inputs.forecast_solar_available_mw
        ),
        wind_dispatch_mw=_frozen(result.wind_dispatch_mw),
        solar_dispatch_mw=_frozen(result.solar_dispatch_mw),
        thermal_dispatch_mw=_frozen(result.thermal_dispatch_mw),
        thermal_committed_mw=_frozen(inputs.thermal_committed_mw),
        must_run_mw=result.must_run_mw,
        fleet_available=_frozen(result.fleet_available),
        battery_names=names,
        battery_power_mw=_frozen(
            np.array([battery.power_mw for battery in batteries])
        ),
        battery_energy_mwh=_frozen(
            np.array([battery.energy_mwh for battery in batteries])
        ),
        battery_charge_mw=_frozen(result.battery_charge_mw),
        battery_discharge_mw=_frozen(result.battery_discharge_mw),
        raise_price_aud_per_mw_h=_frozen(inputs.raise_price_aud_per_mw_h),
        lower_price_aud_per_mw_h=_frozen(inputs.lower_price_aud_per_mw_h),
        battery_raise_mw=_frozen(result.battery_plan.raise_mw),
        battery_lower_mw=_frozen(result.battery_plan.lower_mw),
        offers=tuple(_frozen_steps(stack) for stack in result.offers),
        bids=tuple(_frozen_steps(stack) for stack in result.bids),
    )


def _frozen[T: np.generic](values: npt.NDArray[T]) -> npt.NDArray[T]:
    """Return a read-only copy of an array."""
    copy = np.array(values, copy=True)
    copy.flags.writeable = False
    return copy


def _frozen_steps(steps: PriceSteps) -> PriceSteps:
    """Return a copy of price steps whose arrays are read-only."""
    return PriceSteps(
        _frozen(steps.prices_aud_per_mwh),
        _frozen(steps.quantities_mw),
        _frozen(steps.owners),
    )
