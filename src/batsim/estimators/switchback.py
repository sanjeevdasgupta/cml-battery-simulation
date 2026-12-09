"""Switchback estimator (E0): the benchmark an experiment would give.

Uses the data of a switchback run, in which the whole fleet was on or
off in randomly assigned blocks (Bojinov, Simchi-Levi and Zhao, 2023,
Management Science 69(7), 3759-3777). The first hours of each block
are left out (burn-in), since the state of charge carries the previous
block's operation over. The effect is the difference between the mean
outcome of blocks with the fleet on and blocks with it off, each block
weighted equally. Its standard error is the conservative Neyman
variance of a difference in means across blocks.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import stats

from batsim.estimators.base import EstimateResult
from batsim.observe import AnalystData
from batsim.outcomes import hourly_outcome, outcome_hours


class SwitchbackEstimator:
    """Difference in block means between fleet-on and fleet-off blocks.

    Parameters
    ----------
    block_hours : int
        Length of the experiment's blocks.
    burn_in_hours : int
        Hours left out at the start of each block.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    """

    estimator_id = "switchback"
    uses_switchback_run = True

    def __init__(
        self, block_hours: int, burn_in_hours: int, confidence_level: float
    ) -> None:
        self.block_hours = block_hours
        self.burn_in_hours = burn_in_hours
        self.confidence_level = confidence_level

    def estimate(self, data: AnalystData, outcome: str) -> EstimateResult:
        """Estimate the fleet's average effect on ``outcome``.

        Parameters
        ----------
        data : AnalystData
            Observed data of a switchback run.
        outcome : str
            Outcome identifier from ``batsim.outcomes``.

        Returns
        -------
        EstimateResult
            Estimate, Neyman standard error and normal confidence
            interval; not a number if every block has the same
            assignment.

        Raises
        ------
        ValueError
            If the data are not from a switchback run.
        """
        start = time.perf_counter()
        on = np.asarray(data.fleet_available, dtype=bool)
        if on.all():
            raise ValueError("the switchback estimator needs a switchback run")
        y = hourly_outcome(
            outcome, data.price_aud_per_mwh, data.curtailment_mw
        )
        position = np.arange(data.n_hours)
        block = position // self.block_hours
        kept = outcome_hours(outcome, data.timestamps) & (
            position % self.block_hours >= self.burn_in_hours
        )
        blocks = np.unique(block[kept])
        means = np.array([y[kept & (block == b)].mean() for b in blocks])
        treated = np.array([on[block == b][0] for b in blocks])
        on_means, off_means = means[treated], means[~treated]
        if len(on_means) < 2 or len(off_means) < 2:
            effect = std_error = float("nan")
        else:
            effect = float(on_means.mean() - off_means.mean())
            std_error = float(
                np.sqrt(
                    on_means.var(ddof=1) / len(on_means)
                    + off_means.var(ddof=1) / len(off_means)
                )
            )
        z = float(stats.norm.ppf(0.5 + self.confidence_level / 2))
        return EstimateResult(
            estimator_id=self.estimator_id,
            outcome=outcome,
            estimate=effect,
            std_error=std_error,
            ci_low=effect - z * std_error,
            ci_high=effect + z * std_error,
            runtime_s=time.perf_counter() - start,
        )
