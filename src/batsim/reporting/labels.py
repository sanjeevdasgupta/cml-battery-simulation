"""Names under which the study's results are reported.

Shared by the figures and the appendix tables, so that scenarios,
estimators and outcomes are named the same way everywhere.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

SCENARIOS = {
    "S0": "Base",
    "S1": "Thermal outages",
    "S1b": "Price shocks",
    "S2": "Thermal offer response",
    "S3": "Reserves (FCAS)",
    "S4": "Real forecasts",
    "S5": "Steeper supply curve",
    "S6": "Closest to the real market (S1, S1b, S2, S3 and S4 combined)",
}
"""Scenarios of the main study, in the order they are reported."""
DEEP_DIVE = "S6"
"""Scenario of the deep dives and the extensions, closest to the real
market."""
EXTENSION_SCENARIOS = ("S0", DEEP_DIVE)
"""Scenarios the group-effect and fleet-scaling study is run for."""

ESTIMATORS = {
    "naive_regression": ("E1", "Naive regression"),
    "ml_counterfactual": ("E2a", "Load-based ML, trees"),
    "spline_counterfactual": ("E2b", "Load-based ML, spline"),
    "supply_stack": ("E3a", "Supply stack"),
    "supply_stack_commit": ("E3b", "Supply stack, commitment"),
    "bid_based": ("E4", "Bid-based re-clearing"),
    "switchback": ("E5", "Switchback (benchmark)"),
}
"""Estimators in the default set, in order: number and name."""
EXACT = "bid_based"
"""Estimator that recovers the short-run effect exactly (E4)."""
LEARNED_STACK = "supply_stack"
"""Best estimator without bid data (E3a), used in the extensions."""

BATTERY_GROUPS = {
    "batteries_up_to_1.5h": "≤1.5 h",
    "batteries_1.5_to_3h": "1.5–3 h",
    "batteries_over_3h": ">3 h",
}
"""Storage duration of each battery group, as shown."""


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How one outcome is reported.

    Attributes
    ----------
    title : str
        Name in titles.
    unit : str
        Unit of the reported values.
    scale : float
        Factor from the stored value to the reported unit.
    """

    title: str
    unit: str
    scale: float = 1.0


OUTCOMES = {
    "solar_capture_price": Outcome("Solar capture price", "AUD/MWh"),
    "wind_capture_price": Outcome("Wind capture price", "AUD/MWh"),
    "mean_curtailment": Outcome("Curtailment", "MW"),
    "renewable_revenue_per_mwh_available": Outcome(
        "Renewable revenue per MWh of available wind and solar output",
        "AUD/MWh",
    ),
    "mean_price": Outcome("Average price", "AUD/MWh"),
    "evening_peak_price": Outcome(
        "Evening peak price (18:00 to 21:00)", "AUD/MWh"
    ),
    "negative_price_share": Outcome(
        "Share of hours with a negative price", "percentage points", 100.0
    ),
}
"""Every outcome, in the order they are reported."""


def estimator_label(estimator: str, pad: bool = False) -> str:
    """Return an estimator's number and name.

    Parameters
    ----------
    estimator : str
        Identifier of the estimator.
    pad : bool
        Pad the number to the longest one, so that names line up when
        the labels are stacked.

    Returns
    -------
    str
        Label such as ``"E3a Supply stack"``.
    """
    number, name = ESTIMATORS[estimator]
    width = max(len(code) for code, _ in ESTIMATORS.values()) if pad else 0
    return f"{number:<{width}} {name}"


def scenario_label(scenario: str) -> str:
    """Return a scenario's code and name, such as ``"S0: Base"``."""
    return f"{scenario}: {SCENARIOS[scenario]}"


def group_label(battery: str) -> str:
    """Return a battery group's storage duration, or its name if unknown."""
    return BATTERY_GROUPS.get(battery, battery)


def battery_mw(metadata: Mapping[str, Any]) -> dict[str, float]:
    """Return each battery group's power from a run's metadata.

    Parameters
    ----------
    metadata : mapping
        Metadata a study script writes, with the calibrated market.

    Returns
    -------
    dict of str to float
        Power in MW by battery group, in the calibrated order.
    """
    return {
        battery["name"]: float(battery["power_mw"])
        for battery in metadata["calibrated_market"]["batteries"]
    }
