"""Common interface and result type of all estimators."""

from __future__ import annotations

import dataclasses
from typing import Protocol

from batsim.observe import AnalystData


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
        Estimated average effect of the fleet over the period, in the
        unit of the outcome.
    std_error : float
        Estimated standard error, same unit.
    ci_low, ci_high : float
        Bounds of the confidence interval, same unit.
    runtime_s : float
        Computation time, seconds.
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


class Estimator(Protocol):
    """An estimator of the fleet's average effect on an outcome."""

    estimator_id: str

    def estimate(self, data: AnalystData, outcome: str) -> EstimateResult:
        """Estimate the fleet's average effect on ``outcome``."""
        ...
