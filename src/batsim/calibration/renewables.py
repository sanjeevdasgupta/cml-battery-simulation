"""Wind and solar offer curves measured from their bids.

South Australian wind and solar farms offer their available output in
price bands: much of it at or near the price floor, to make sure it is
dispatched, and the rest at prices just below zero or, for some solar,
near the price cap. For each technology, the observed bids are turned
into an offer curve: available output is split into equal tranches,
each offered at the volume-weighted quantile of observed offer prices
at the tranche's midpoint. As the Australian Energy Regulator puts
it, "If wind and solar generating conditions are optimal, they may
need to bid capacity at negative prices to guarantee dispatch" (State
of the energy market 2025, Chapter 2, Section 2.3.1,
https://www.aer.gov.au/system/files/2025-08/State%20of%20the%20energy%20market%202025%20-%20Chapter%202%20-%20National%20Electricity%20Market.pdf).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from batsim.data.prepare import SOLAR, WIND
from batsim.types import FloatArray


@dataclasses.dataclass(frozen=True)
class RenewableOffers:
    """Offer curves of wind and solar.

    Each technology offers its available output in equal tranches, in
    the order of these prices.

    Attributes
    ----------
    wind_prices_aud_per_mwh, solar_prices_aud_per_mwh : tuple of float
        Offer price of each tranche, AUD/MWh, in increasing order.
    """

    wind_prices_aud_per_mwh: tuple[float, ...]
    solar_prices_aud_per_mwh: tuple[float, ...]


def calibrate_renewable_offers(
    volumes: pd.DataFrame, n_steps: int
) -> RenewableOffers:
    """Build each technology's offer curve from observed offer volumes.

    Parameters
    ----------
    volumes : pandas.DataFrame
        ``technology``, ``price_aud_per_mwh`` and ``volume_mwh``, as
        written by :func:`batsim.data.prepare.renewable_offer_volumes`,
        pooled over the sampled months.
    n_steps : int
        Number of equal tranches per technology.

    Returns
    -------
    RenewableOffers
    """

    def curve(technology: str) -> tuple[float, ...]:
        rows = volumes.loc[volumes["technology"] == technology]
        if rows.empty:
            raise ValueError(f"no offer data for {technology}")
        return tuple(
            float(price)
            for price in tranche_prices(
                rows["price_aud_per_mwh"].to_numpy(dtype=np.float64),
                rows["volume_mwh"].to_numpy(dtype=np.float64),
                n_steps,
            )
        )

    return RenewableOffers(
        wind_prices_aud_per_mwh=curve(WIND),
        solar_prices_aud_per_mwh=curve(SOLAR),
    )


def tranche_prices(
    prices: FloatArray, volumes: FloatArray, n_steps: int
) -> FloatArray:
    """Return the volume-weighted price quantile at each tranche's middle.

    Parameters
    ----------
    prices : numpy.ndarray of float
        Offer prices, AUD/MWh.
    volumes : numpy.ndarray of float
        Volume offered at each price, MWh.
    n_steps : int
        Number of equal tranches.

    Returns
    -------
    numpy.ndarray of float
        ``n_steps`` prices in increasing order.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    order = np.argsort(prices, kind="stable")
    sorted_prices = prices[order]
    cumulative = np.cumsum(volumes[order])
    middles = (np.arange(n_steps) + 0.5) / n_steps * cumulative[-1]
    index = np.searchsorted(cumulative, middles, side="left")
    selected: FloatArray = sorted_prices[index]
    return selected
