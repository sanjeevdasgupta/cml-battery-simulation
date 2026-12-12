"""Bid-based counterfactual (E4): re-clear the market without batteries.

For each hour, the market is cleared again from the observed offers
and bids with the batteries' own steps removed and everything else
unchanged. The fleet's effect on each outcome is its value on the
observed market path minus its value on the re-cleared one. This
follows the fixed-bid approach of Karaduman (2021), Economics of
grid-scale energy storage in wholesale electricity markets, MIT CEEPR
Working Paper 2021-005.

The estimate measures the short-run effect: it assumes no other
participant would have offered differently without the batteries.
The market is re-cleared with the same rules the simulation uses, so
the estimator has no error from modelling the market itself. Given
the observed offers, it involves no sampling error, so its standard
error is reported as zero.
"""

from __future__ import annotations

import dataclasses
import time

from batsim.estimators.base import EstimateResult, build_results
from batsim.market.offers import SOLAR, WIND, without_owners
from batsim.market.period import clear_hours
from batsim.observe import AnalystData
from batsim.outcomes import OUTCOMES, MarketPath, outcome_effects


class BidBasedCounterfactual:
    """Re-clear each hour with the battery offers and bids removed."""

    estimator_id = "bid_based"

    def estimate(self, data: AnalystData) -> list[EstimateResult]:
        """Estimate the fleet's effect on every outcome.

        Parameters
        ----------
        data : AnalystData
            Observed data of one period.

        Returns
        -------
        list of EstimateResult
            One estimate per outcome, with zero standard error.
        """
        start = time.perf_counter()
        effects = outcome_effects(
            data.path, counterfactual_without_batteries(data)
        )
        return build_results(
            self.estimator_id,
            effects,
            dict.fromkeys(OUTCOMES, 0.0),
            confidence_level=0.95,
            runtime_s=time.perf_counter() - start,
        )


def counterfactual_without_batteries(data: AnalystData) -> MarketPath:
    """Clear every hour again without any battery offers or bids.

    Parameters
    ----------
    data : AnalystData
        Observed data of one period.

    Returns
    -------
    MarketPath
        Counterfactual price and wind and solar dispatch in each hour,
        with the observed availability.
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
    return dataclasses.replace(
        data.path,
        price_aud_per_mwh=cleared.price_aud_per_mwh,
        wind_dispatch_mw=renewables[:, 0],
        solar_dispatch_mw=renewables[:, 1],
    )
