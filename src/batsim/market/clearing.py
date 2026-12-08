"""Uniform-price clearing of the energy market for one hour.

Demand is served by the cheapest offers first. The price is set by the
highest-priced offer needed to meet demand, as in the NEM: "The
highest-priced offer needed to meet demand sets the 5-minute price in
each region" (Australian Energy Regulator, 2025, State of the energy
market 2025, Chapter 2: National Electricity Market, Box 2.1).

Must-run generation (output that has to stay online for system
security) is dispatched before the auction and never sets the price.
Besides fixed demand, participants such as batteries can bid to buy
electricity. A bid is served only if the price does not exceed it.
Fixed demand is served before any bid. If supply is short, unserved
demand sets the price at the market price cap.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

from batsim.market.offers import PriceSteps

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

QUANTITY_TOLERANCE_MW = 1e-9


@dataclasses.dataclass(frozen=True)
class ClearingResult:
    """Outcome of clearing the market for one hour.

    Attributes
    ----------
    price_aud_per_mwh : float
        Market clearing price, AUD/MWh.
    must_run_dispatch_mw : float
        Dispatched must-run generation, MW.
    offer_dispatch_mw : numpy.ndarray of float
        Accepted quantity of each offer, MW, in the order of the offers.
    bid_dispatch_mw : numpy.ndarray of float
        Accepted quantity of each bid, MW, in the order of the bids.
    unserved_demand_mw : float
        Fixed demand that could not be served, MW.
    """

    price_aud_per_mwh: float
    must_run_dispatch_mw: float
    offer_dispatch_mw: FloatArray
    bid_dispatch_mw: FloatArray
    unserved_demand_mw: float


def clear_market(
    demand_mw: float,
    must_run_mw: float,
    offers: PriceSteps,
    bids: PriceSteps,
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: float,
) -> ClearingResult:
    """Clear the energy market for one hour.

    Offers are accepted from the cheapest up; bids from the highest
    down, after fixed demand. Steps with the same price are accepted
    in proportion to their size.

    Parameters
    ----------
    demand_mw : float
        Fixed demand that must be served if possible, MW.
    must_run_mw : float
        Generation that runs regardless of price, MW. It serves demand
        first; only if it exceeds demand is it cut back.
    offers : PriceSteps
        Offers to sell, priced between the floor and the cap.
    bids : PriceSteps
        Bids to buy, priced between the floor and the cap.
    price_floor_aud_per_mwh, price_cap_aud_per_mwh : float
        Market price floor and cap, AUD/MWh.

    Returns
    -------
    ClearingResult
        Price, dispatched must-run generation, accepted quantities and
        unserved demand.

    Notes
    -----
    Where supply and demand meet exactly at a step boundary, any price
    between the last accepted and the next rejected step clears the
    market. The lowest such price is used, consistent with the price
    being set by the highest-priced accepted offer.
    """
    _check_inputs(
        demand_mw,
        must_run_mw,
        offers,
        bids,
        price_floor_aud_per_mwh,
        price_cap_aud_per_mwh,
    )
    supply_prices, supply_group = np.unique(
        offers.prices_aud_per_mwh, return_inverse=True
    )
    supply_totals = np.bincount(
        supply_group,
        weights=offers.quantities_mw,
        minlength=len(supply_prices),
    )
    bid_prices_ascending, bid_group = np.unique(
        bids.prices_aud_per_mwh, return_inverse=True
    )
    bid_totals = np.bincount(
        bid_group,
        weights=bids.quantities_mw,
        minlength=len(bid_prices_ascending),
    )
    # Demand side, highest price first; fixed demand comes before bids.
    demand_prices = np.concatenate(
        [[price_cap_aud_per_mwh], bid_prices_ascending[::-1]]
    )
    must_run_dispatch = min(must_run_mw, demand_mw)
    residual_demand = demand_mw - must_run_dispatch
    demand_totals = np.concatenate([[residual_demand], bid_totals[::-1]])

    supply_accepted, demand_accepted = _match(
        supply_prices, supply_totals, demand_prices, demand_totals
    )
    price = _clearing_price(
        supply_prices,
        supply_totals,
        supply_accepted,
        demand_prices,
        demand_totals,
        demand_accepted,
        price_floor_aud_per_mwh,
        price_cap_aud_per_mwh,
    )
    offer_dispatch = _share_out(
        supply_accepted, supply_totals, supply_group, offers.quantities_mw
    )
    bid_accepted = demand_accepted[1:][::-1]
    bid_dispatch = _share_out(
        bid_accepted, bid_totals, bid_group, bids.quantities_mw
    )
    return ClearingResult(
        price_aud_per_mwh=price,
        must_run_dispatch_mw=must_run_dispatch,
        offer_dispatch_mw=offer_dispatch,
        bid_dispatch_mw=bid_dispatch,
        unserved_demand_mw=float(residual_demand - demand_accepted[0]),
    )


def _check_inputs(
    demand_mw: float,
    must_run_mw: float,
    offers: PriceSteps,
    bids: PriceSteps,
    price_floor: float,
    price_cap: float,
) -> None:
    """Reject inputs the clearing cannot handle."""
    if demand_mw < 0 or must_run_mw < 0:
        raise ValueError("demand and must-run output must be non-negative")
    if price_floor >= price_cap:
        raise ValueError("price floor must be below price cap")
    for name, steps in (("offer", offers), ("bid", bids)):
        prices = steps.prices_aud_per_mwh
        if np.any(prices < price_floor) or np.any(prices > price_cap):
            raise ValueError(f"{name} prices must lie within floor and cap")


def _match(
    supply_prices: FloatArray,
    supply_totals: FloatArray,
    demand_prices: FloatArray,
    demand_totals: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Accept supply and demand groups while supply is not dearer.

    Supply groups are in ascending price order and demand groups in
    descending order. Returns the accepted quantity of each group.
    """
    supply_left = supply_totals.copy()
    demand_left = demand_totals.copy()
    supply_index = 0
    demand_index = 0
    while supply_index < len(supply_left) and demand_index < len(demand_left):
        if supply_left[supply_index] <= QUANTITY_TOLERANCE_MW:
            supply_index += 1
            continue
        if demand_left[demand_index] <= QUANTITY_TOLERANCE_MW:
            demand_index += 1
            continue
        if supply_prices[supply_index] > demand_prices[demand_index]:
            break
        traded = min(supply_left[supply_index], demand_left[demand_index])
        supply_left[supply_index] -= traded
        demand_left[demand_index] -= traded
    return supply_totals - supply_left, demand_totals - demand_left


def _clearing_price(
    supply_prices: FloatArray,
    supply_totals: FloatArray,
    supply_accepted: FloatArray,
    demand_prices: FloatArray,
    demand_totals: FloatArray,
    demand_accepted: FloatArray,
    price_floor: float,
    price_cap: float,
) -> float:
    """Return the lowest price consistent with the accepted quantities.

    Any accepted offer must be priced at or below the clearing price,
    and any offer with quantity left over at or above it; the reverse
    holds for demand. The lowest price satisfying all four conditions
    is returned.
    """
    tolerance = QUANTITY_TOLERANCE_MW
    supply_used = supply_accepted > tolerance
    supply_spare = supply_totals - supply_accepted > tolerance
    demand_unserved = demand_totals - demand_accepted > tolerance
    lower_bounds = [price_floor]
    if np.any(supply_used):
        lower_bounds.append(float(supply_prices[supply_used].max()))
    if np.any(demand_unserved):
        lower_bounds.append(float(demand_prices[demand_unserved].max()))
    lowest = max(lower_bounds)
    upper_bounds = [price_cap]
    if np.any(supply_spare):
        upper_bounds.append(float(supply_prices[supply_spare].min()))
    demand_served = demand_accepted > tolerance
    if np.any(demand_served):
        upper_bounds.append(float(demand_prices[demand_served].min()))
    if lowest > min(upper_bounds) + 1e-6:
        raise RuntimeError("no price is consistent with the dispatch")
    return float(min(lowest, price_cap))


def _share_out(
    group_accepted: FloatArray,
    group_totals: FloatArray,
    step_group: IntArray,
    step_quantities: FloatArray,
) -> FloatArray:
    """Split each group's accepted quantity in proportion to step size."""
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(group_totals > 0, group_accepted / group_totals, 0.0)
    dispatch: FloatArray = share[step_group] * step_quantities
    return dispatch
