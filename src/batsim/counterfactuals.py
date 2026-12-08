"""Counterfactual runs that give the true effect of the batteries.

The short-run counterfactual clears the market again in every hour
with the batteries removed and every other participant's offers held
exactly as submitted in the factual run. The difference between the
factual and this counterfactual outcome is the batteries' short-run
effect: their effect on prices and curtailment before any other
participant changes its offers in response.
"""

from __future__ import annotations

from batsim.config import SimConfig
from batsim.market.offers import without_owners
from batsim.simulate import BatteryOperation, SimResult, clear_period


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
    )
