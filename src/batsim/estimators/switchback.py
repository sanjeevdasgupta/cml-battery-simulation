"""Switchback estimator (E5): the benchmark an experiment would give.

Uses the data of a switchback run, in which the whole fleet was on or
off in randomly assigned blocks (Bojinov, Simchi-Levi and Zhao, 2023,
Management Science 69(7), 3759-3777). The effect on each outcome is
its value over the hours of blocks with the fleet on minus its value
over the hours of blocks with it off. For outcomes that are averages
over hours, and blocks of equal length, this is the difference in
block means. The standard error comes from resampling whole blocks
with replacement within each arm, which also covers outcomes that are
ratios, such as capture prices.

The first hours of each block can be left out (burn-in); since blocks
start at the same hour every day, a burn-in also leaves those hours of
the day out of the estimate.
"""

from __future__ import annotations

import time

import numpy as np

from batsim.estimators.base import (
    EstimateResult,
    bootstrap_std_errors,
    build_results,
)
from batsim.observe import AnalystData
from batsim.outcomes import OUTCOMES, MarketPath, outcome_value
from batsim.types import BoolArray, IntArray


class SwitchbackEstimator:
    """Difference between hours with the fleet on and with it off.

    Parameters
    ----------
    block_hours : int
        Length of the experiment's blocks.
    burn_in_hours : int
        Hours left out at the start of each block.
    confidence_level : float
        Coverage of the confidence interval, between 0 and 1.
    bootstrap_replications : int
        Number of resamples of blocks for the standard error.
    seed : int
        Seed of the resampling.
    """

    estimator_id = "switchback"
    uses_switchback_run = True

    def __init__(
        self,
        block_hours: int,
        burn_in_hours: int,
        confidence_level: float,
        bootstrap_replications: int,
        seed: int,
    ) -> None:
        self.block_hours = block_hours
        self.burn_in_hours = burn_in_hours
        self.confidence_level = confidence_level
        self.bootstrap_replications = bootstrap_replications
        self.seed = seed

    def estimate(self, data: AnalystData) -> list[EstimateResult]:
        """Estimate the fleet's effect on every outcome.

        Parameters
        ----------
        data : AnalystData
            Observed data of a switchback run.

        Returns
        -------
        list of EstimateResult
            One estimate per outcome, with standard error from
            resampling blocks and a normal confidence interval; not a
            number if either arm has fewer than two blocks.

        Raises
        ------
        ValueError
            If the data are not from a switchback run.
        """
        start = time.perf_counter()
        on = np.asarray(data.fleet_available, dtype=bool)
        if on.all():
            raise ValueError("the switchback estimator needs a switchback run")
        path = data.path
        on_blocks, off_blocks = self._arm_blocks(on)
        rng = np.random.default_rng(self.seed)
        replicates = [
            _contrast(
                path,
                _resampled(on_blocks, rng),
                _resampled(off_blocks, rng),
            )
            for _ in range(self.bootstrap_replications)
            if min(len(on_blocks), len(off_blocks)) >= 2
        ]
        std_errors = (
            bootstrap_std_errors(replicates)
            if replicates
            else dict.fromkeys(OUTCOMES, float("nan"))
        )
        return build_results(
            self.estimator_id,
            self.block_contrast(path, on),
            std_errors,
            self.confidence_level,
            time.perf_counter() - start,
        )

    def block_contrast(
        self, path: MarketPath, on: BoolArray
    ) -> dict[str, float]:
        """Return each outcome over fleet-on hours minus fleet-off hours.

        Parameters
        ----------
        path : MarketPath
            Hourly market quantities.
        on : numpy.ndarray of bool
            True in the hours of blocks with the fleet on.

        Returns
        -------
        dict of str to float
            Effect on each outcome; not a number if either arm has
            fewer than two blocks.
        """
        on_blocks, off_blocks = self._arm_blocks(on)
        if min(len(on_blocks), len(off_blocks)) < 2:
            return dict.fromkeys(OUTCOMES, float("nan"))
        return _contrast(
            path, np.concatenate(on_blocks), np.concatenate(off_blocks)
        )

    def _arm_blocks(
        self, on: BoolArray
    ) -> tuple[list[IntArray], list[IntArray]]:
        """Return the hours kept in each block, by arm."""
        position = np.arange(len(on))
        block = position // self.block_hours
        kept = position % self.block_hours >= self.burn_in_hours
        on_blocks: list[IntArray] = []
        off_blocks: list[IntArray] = []
        for number in np.unique(block):
            rows = np.flatnonzero((block == number) & kept)
            if len(rows):
                (on_blocks if on[rows[0]] else off_blocks).append(rows)
        return on_blocks, off_blocks


def _resampled(blocks: list[IntArray], rng: np.random.Generator) -> IntArray:
    """Hours of as many blocks as given, drawn with replacement."""
    chosen = rng.integers(0, len(blocks), size=len(blocks))
    rows: IntArray = np.concatenate([blocks[i] for i in chosen])
    return rows


def _contrast(
    path: MarketPath, on_rows: IntArray, off_rows: IntArray
) -> dict[str, float]:
    """Each outcome over ``on_rows`` minus over ``off_rows``."""
    on_path, off_path = path.take(on_rows), path.take(off_rows)
    return {
        outcome: outcome_value(outcome, on_path)
        - outcome_value(outcome, off_path)
        for outcome in OUTCOMES
    }
