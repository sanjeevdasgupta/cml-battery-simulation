"""Clear the energy market in every hour of a period.

Used both by the simulation and by estimators that rebuild the market
from observed offers and bids, so both apply the same market rules.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from batsim.market.clearing import clear_market
from batsim.market.offers import PriceSteps
from batsim.types import FloatArray


@dataclasses.dataclass(frozen=True)
class PeriodClearing:
    """Hour-by-hour outcome of clearing the market over a period.

    Attributes
    ----------
    offers, bids : tuple of PriceSteps
        Offers and bids cleared in each hour.
    price_aud_per_mwh : numpy.ndarray of float
        Clearing price in each hour, AUD/MWh.
    must_run_dispatch_mw : numpy.ndarray of float
        Dispatched must-run generation in each hour, MW.
    offer_dispatch_mw, bid_dispatch_mw : tuple of numpy.ndarray
        Accepted quantity of each offer and bid in each hour, MW, in
        the order of ``offers`` and ``bids``.
    unserved_demand_mw : numpy.ndarray of float
        Demand that could not be served in each hour, MW.
    rooftop_spill_mw : numpy.ndarray of float
        Rooftop solar surplus that no bid took in each hour, MW.
    """

    offers: tuple[PriceSteps, ...]
    bids: tuple[PriceSteps, ...]
    price_aud_per_mwh: FloatArray
    must_run_dispatch_mw: FloatArray
    offer_dispatch_mw: tuple[FloatArray, ...]
    bid_dispatch_mw: tuple[FloatArray, ...]
    unserved_demand_mw: FloatArray
    rooftop_spill_mw: FloatArray

    def offer_dispatch_by(self, owners: Sequence[str]) -> FloatArray:
        """Return accepted offers per hour for each of ``owners``, MW.

        The result has one row per hour and one column per owner.
        """
        return _by_owner(self.offers, self.offer_dispatch_mw, owners)

    def bid_dispatch_by(self, owners: Sequence[str]) -> FloatArray:
        """Return accepted bids per hour for each of ``owners``, MW.

        The result has one row per hour and one column per owner.
        """
        return _by_owner(self.bids, self.bid_dispatch_mw, owners)


def clear_hours(
    demand_mw: FloatArray,
    must_run_mw: float,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: FloatArray,
) -> PeriodClearing:
    """Clear the market separately in each hour.

    Parameters
    ----------
    demand_mw : numpy.ndarray of float
        Fixed demand in each hour, MW.
    must_run_mw : float
        Generation that runs regardless of price, MW.
    offers, bids : sequence of PriceSteps
        Offers and bids, one stack per hour.
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.
    price_cap_aud_per_mwh : numpy.ndarray of float
        Market price cap in each hour, AUD/MWh.

    Returns
    -------
    PeriodClearing
        Prices and accepted quantities in each hour.
    """
    n_hours = len(demand_mw)
    if not len(offers) == len(bids) == len(price_cap_aud_per_mwh) == n_hours:
        raise ValueError("need demand, offers, bids and a cap for each hour")
    results = [
        clear_market(
            float(demand_mw[hour]),
            must_run_mw,
            offers[hour],
            bids[hour],
            price_floor_aud_per_mwh,
            float(price_cap_aud_per_mwh[hour]),
        )
        for hour in range(n_hours)
    ]
    return PeriodClearing(
        offers=tuple(offers),
        bids=tuple(bids),
        price_aud_per_mwh=np.array([r.price_aud_per_mwh for r in results]),
        must_run_dispatch_mw=np.array(
            [r.must_run_dispatch_mw for r in results]
        ),
        offer_dispatch_mw=tuple(r.offer_dispatch_mw for r in results),
        bid_dispatch_mw=tuple(r.bid_dispatch_mw for r in results),
        unserved_demand_mw=np.array([r.unserved_demand_mw for r in results]),
        rooftop_spill_mw=np.array([r.rooftop_spill_mw for r in results]),
    )


def _by_owner(
    steps: Sequence[PriceSteps],
    dispatch: Sequence[FloatArray],
    owners: Sequence[str],
) -> FloatArray:
    """Sum accepted quantities per hour and owner."""
    totals = np.zeros((len(steps), len(owners)))
    for hour, (stack, accepted) in enumerate(
        zip(steps, dispatch, strict=True)
    ):
        for column, owner in enumerate(owners):
            totals[hour, column] = accepted[stack.owners == owner].sum()
    return totals
