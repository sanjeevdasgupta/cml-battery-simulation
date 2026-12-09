"""Bid-based counterfactual: re-clear the market without the batteries.

For each hour, the market is cleared again from the observed offers
and bids with the batteries' own steps removed and everything else
unchanged. The fleet's effect is the observed outcome minus this
counterfactual outcome, averaged over hours. This follows the fixed-bid
approach of Karaduman (2021), Economics of grid-scale energy storage in
wholesale electricity markets, MIT CEEPR Working Paper 2021-005.

The estimate measures the short-run effect: it assumes no other
participant would have offered differently without the batteries.
The market is re-cleared with the same rules the simulation uses, so
the estimator has no error from modelling the market itself. Given
the observed offers, it involves no sampling error, so its standard
error is reported as zero.
"""

from __future__ import annotations

import time

from batsim.estimators.base import EstimateResult
from batsim.market.offers import SOLAR, WIND, without_owners
from batsim.market.period import clear_hours
from batsim.observe import AnalystData
from batsim.outcomes import curtailment_mw, hourly_outcome, outcome_hours
from batsim.types import FloatArray


class BidBasedCounterfactual:
    """Re-clear each hour with the battery offers and bids removed."""

    estimator_id = "bid_based"

    def estimate(self, data: AnalystData, outcome: str) -> EstimateResult:
        """Estimate the fleet's average effect on ``outcome``.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.
        outcome : str
            Outcome identifier from ``batsim.outcomes``.

        Returns
        -------
        EstimateResult
            Estimate, with zero standard error.
        """
        start = time.perf_counter()
        price, curtailment = counterfactual_without_batteries(data)
        observed = hourly_outcome(
            outcome, data.price_aud_per_mwh, data.curtailment_mw
        )
        without = hourly_outcome(outcome, price, curtailment)
        hours = outcome_hours(outcome, data.timestamps)
        effect = float((observed - without)[hours].mean())
        return EstimateResult(
            estimator_id=self.estimator_id,
            outcome=outcome,
            estimate=effect,
            std_error=0.0,
            ci_low=effect,
            ci_high=effect,
            runtime_s=time.perf_counter() - start,
        )


def counterfactual_without_batteries(
    data: AnalystData,
) -> tuple[FloatArray, FloatArray]:
    """Clear every hour again without any battery offers or bids.

    Parameters
    ----------
    data : AnalystData
        Observed data of one period.

    Returns
    -------
    price : numpy.ndarray of float
        Counterfactual price in each hour, AUD/MWh.
    curtailment : numpy.ndarray of float
        Counterfactual wind and solar curtailment in each hour, MW.
    """
    batteries = data.battery_names
    cleared = clear_hours(
        data.demand_mw,
        data.must_run_mw,
        [without_owners(stack, batteries) for stack in data.offers],
        [without_owners(stack, batteries) for stack in data.bids],
        data.price_floor_aud_per_mwh,
        data.price_cap_aud_per_mwh,
    )
    renewables = cleared.offer_dispatch_by([WIND, SOLAR])
    curtailment = curtailment_mw(
        data.wind_available_mw,
        data.solar_available_mw,
        renewables[:, 0],
        renewables[:, 1],
    )
    return cleared.price_aud_per_mwh, curtailment
