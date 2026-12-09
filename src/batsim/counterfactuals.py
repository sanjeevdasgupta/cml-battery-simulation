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
"""

from __future__ import annotations

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.offer_response import forecast_residual_demand_mw
from batsim.config import SimConfig
from batsim.market.offers import without_owners
from batsim.simulate import (
    BatteryOperation,
    SimResult,
    ThermalConditions,
    build_offers_and_bids,
    clear_period,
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
