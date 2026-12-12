"""Common interface, result type and helpers of all estimators.

Every estimator builds what the market would have looked like without
the batteries and returns its estimate of the fleet's effect on every
outcome in ``batsim.outcomes.OUTCOMES`` from one call, so that models
are fitted once rather than once per outcome.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
from scipy import stats

from batsim.observe import AnalystData
from batsim.outcomes import OUTCOMES


@dataclasses.dataclass(frozen=True)
class EstimateResult:
    """One estimate of the fleet's effect on one outcome.

    Attributes
    ----------
    estimator_id : str
        Name of the estimator.
    outcome : str
        Outcome the effect refers to (see ``batsim.outcomes``).
    estimate : float
        Estimated effect of the fleet over the period, in the unit of
        the outcome.
    std_error : float
        Estimated standard error, same unit.
    ci_low, ci_high : float
        Bounds of the confidence interval, same unit.
    runtime_s : float
        Computation time of the call that estimated every outcome,
        seconds.
    extrapolated_share : float
        For estimators that predict outside the data they learn from,
        the share of the outcome's hours whose counterfactual lies
        outside that range; not a number for the others.
    """

    estimator_id: str
    outcome: str
    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    runtime_s: float
    extrapolated_share: float = float("nan")


OperationChange = Mapping[str, float]
"""Factor applied to the observed operation of each battery named; zero
removes it, above one scales it up. Batteries not named keep their
observed operation."""

FLEET_REMOVED = "fleet_removed"
"""Name of the change that removes every battery: the fleet effect."""


def fleet_removed(battery_names: Sequence[str]) -> OperationChange:
    """Return the change that removes every battery."""
    return dict.fromkeys(battery_names, 0.0)


class Estimator(Protocol):
    """An estimator of the fleet's effect on every outcome."""

    estimator_id: str

    def estimate(self, data: AnalystData) -> list[EstimateResult]:
        """Estimate the fleet's effect on each outcome in ``OUTCOMES``."""
        ...


class OperationChangeEstimator(Estimator, Protocol):
    """An estimator that can also evaluate other changes in operation.

    The effect of a change is each outcome with the observed operation
    minus with the changed operation, so removing batteries gives
    their effect as usual.
    """

    def estimate_changes(
        self, data: AnalystData, changes: Mapping[str, OperationChange]
    ) -> dict[str, list[EstimateResult]]:
        """Estimate the effect of each named change on every outcome."""
        ...


def build_results(
    estimator_id: str,
    effects: Mapping[str, float],
    std_errors: Mapping[str, float],
    confidence_level: float,
    runtime_s: float,
    extrapolated_share: Mapping[str, float] | None = None,
) -> list[EstimateResult]:
    """Return one result per outcome with a normal confidence interval.

    Parameters
    ----------
    estimator_id : str
        Name of the estimator.
    effects, std_errors : mapping of str to float
        Estimated effect and its standard error for each outcome.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    runtime_s : float
        Computation time of the estimator's call, seconds.
    extrapolated_share : mapping of str to float, optional
        Share of each outcome's hours that needed extrapolation.

    Returns
    -------
    list of EstimateResult
        One result per outcome, in ``OUTCOMES`` order.
    """
    z = float(stats.norm.ppf(0.5 + confidence_level / 2))
    shares = extrapolated_share or {}
    return [
        EstimateResult(
            estimator_id=estimator_id,
            outcome=outcome,
            estimate=effects[outcome],
            std_error=std_errors[outcome],
            ci_low=effects[outcome] - z * std_errors[outcome],
            ci_high=effects[outcome] + z * std_errors[outcome],
            runtime_s=runtime_s,
            extrapolated_share=shares.get(outcome, float("nan")),
        )
        for outcome in OUTCOMES
    ]


def bootstrap_std_errors(
    replicates: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    """Return the standard deviation of each outcome's bootstrap effects.

    Parameters
    ----------
    replicates : sequence of mapping of str to float
        Effects on every outcome from each bootstrap resample.

    Returns
    -------
    dict of str to float
        Standard deviation across resamples for each outcome, leaving
        out resamples in which the outcome is undefined; not a number
        if fewer than two resamples define it.
    """
    std_errors = {}
    for outcome in OUTCOMES:
        values = np.array([effects[outcome] for effects in replicates])
        finite = values[np.isfinite(values)]
        std_errors[outcome] = (
            float(finite.std(ddof=1)) if len(finite) >= 2 else float("nan")
        )
    return std_errors
