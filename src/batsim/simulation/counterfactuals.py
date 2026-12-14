"""Counterfactual runs that give the true effect of the batteries.

The short-run counterfactual clears the market again in every hour
with the batteries removed and every other participant's offers held
exactly as submitted in the factual run. The difference between the
factual and this counterfactual outcome is the batteries' short-run
effect: their effect on prices and curtailment before any other
participant changes its offers in response.

The long-run counterfactual also lets thermal firms change their
offers: they respond to forecast residual demand without batteries
(scenario S2), with the same inputs and thermal outages. Without that
response, it equals the short-run counterfactual. Following Karaduman
(2021, MIT CEEPR Working Paper 2021-005), the difference between the
factual and this counterfactual is the batteries' effect including
the strategic response of other firms.

Per battery (Hudgens and Halloran, 2008, Journal of the American
Statistical Association 103(482), 832-842), two further runs remove
one battery j:

- with the other batteries' plans held fixed, re-clearing the factual
  market: the difference is j's direct effect;
- with the other batteries re-planning, re-running the simulation with
  the same seeds: the difference is the total effect of removing j.
  Its difference from the direct effect is the spillover through
  prices.
"""

from __future__ import annotations

import dataclasses

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.offer_response import forecast_residual_demand_mw
from batsim.config import SimConfig
from batsim.inputs.days import InputDays
from batsim.market.offers import without_owners
from batsim.seeds import SeedBundle
from batsim.simulation.run import (
    BatteryOperation,
    SimResult,
    ThermalConditions,
    build_offers_and_bids,
    clear_period,
    run_simulation,
)


def short_run_counterfactual(
    factual: SimResult, config: SimConfig
) -> SimResult:
    """Clear the factual market again without any battery.

    Parameters
    ----------
    factual : SimResult
        Factual run, whose inputs and non-battery offers are reused.
    config : SimConfig
        Simulation configuration (price limits).

    Returns
    -------
    SimResult
        Hourly outcome without batteries.
    """
    batteries = factual.battery_plan.names
    offers = [without_owners(stack, batteries) for stack in factual.offers]
    bids = [without_owners(stack, batteries) for stack in factual.bids]
    return clear_period(
        config,
        factual.inputs,
        offers,
        bids,
        factual.must_run_mw,
        BatteryOperation.none(factual.inputs.n_hours),
        factual.thermal,
    )


def long_run_counterfactual(
    factual: SimResult, config: SimConfig, market: CalibratedMarket
) -> SimResult:
    """Simulate the factual period again without any battery.

    Parameters
    ----------
    factual : SimResult
        Factual run, whose inputs and thermal outages are reused.
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components.

    Returns
    -------
    SimResult
        Hourly outcome without batteries, with thermal offers set for
        forecast residual demand without batteries.
    """
    inputs = factual.inputs
    shift = (
        market.offer_response.shift_mw(forecast_residual_demand_mw(inputs))
        if config.offer_response.enabled
        else factual.thermal.shift_mw
    )
    thermal = ThermalConditions(factual.thermal.outage_share, shift)
    offers, bids = build_offers_and_bids(config, market, inputs, thermal)
    return clear_period(
        config,
        inputs,
        offers,
        bids,
        factual.must_run_mw,
        BatteryOperation.none(inputs.n_hours),
        thermal,
    )


def with_fleet_scaled_fixed(
    factual: SimResult, config: SimConfig, factor: float
) -> SimResult:
    """Clear the factual market again with the fleet's plan scaled.

    Every battery's plan is multiplied by ``factor`` without being
    re-optimised, and every other participant keeps its factual
    offers. The difference from the factual run is the direct effect
    of scaling the fleet's operation.

    Parameters
    ----------
    factual : SimResult
        Factual run.
    config : SimConfig
        Simulation configuration (price limits).
    factor : float
        Non-negative factor applied to every battery's plan.

    Returns
    -------
    SimResult
        Hourly outcome with the scaled plan.
    """
    batteries = factual.battery_plan.names
    offers = [without_owners(stack, batteries) for stack in factual.offers]
    bids = [without_owners(stack, batteries) for stack in factual.bids]
    return clear_period(
        config,
        factual.inputs,
        offers,
        bids,
        factual.must_run_mw,
        factual.battery_plan.scaled(factor),
        factual.thermal,
    )


def without_battery_fixed(
    factual: SimResult, config: SimConfig, battery: str
) -> SimResult:
    """Clear the factual market again without one battery.

    Every other battery keeps its factual plan, and every other
    participant its factual offers.

    Parameters
    ----------
    factual : SimResult
        Factual run.
    config : SimConfig
        Simulation configuration (price limits).
    battery : str
        Name of the battery removed.

    Returns
    -------
    SimResult
        Hourly outcome without the battery.
    """
    batteries = factual.battery_plan.names
    offers = [without_owners(stack, batteries) for stack in factual.offers]
    bids = [without_owners(stack, batteries) for stack in factual.bids]
    return clear_period(
        config,
        factual.inputs,
        offers,
        bids,
        factual.must_run_mw,
        factual.battery_plan.without(battery),
        factual.thermal,
    )


def without_battery_adapted(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    seed: int,
    battery: str,
) -> SimResult:
    """Simulate the replication again without one battery.

    The other batteries re-plan, with the replication's inputs and
    random numbers.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration.
    market : CalibratedMarket
        Calibrated market components, including the full fleet.
    days : InputDays
        Historical days the inputs are drawn from.
    seed : int
        Replication seed, shared with the factual run.
    battery : str
        Name of the battery removed.

    Returns
    -------
    SimResult
        Outcome of the run without the battery.
    """
    if battery not in {b.name for b in market.batteries}:
        raise ValueError(f"no battery named {battery!r}")
    smaller = dataclasses.replace(
        market,
        batteries=tuple(b for b in market.batteries if b.name != battery),
    )
    return run_simulation(config, smaller, days, SeedBundle.from_seed(seed))
