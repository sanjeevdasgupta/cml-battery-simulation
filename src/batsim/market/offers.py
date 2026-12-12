"""Offers to sell and bids to buy electricity in one hour.

Each participant submits price steps: a quantity it is willing to
sell (or buy) at a given price. The NEM works the same way: "Power
stations make offers to supply quantities of electricity in different
price bands" (Australian Energy Regulator, 2025, State of the energy
market 2025, Chapter 2: National Electricity Market, Box 2.1).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import numpy as np

from batsim.types import FloatArray, StrArray

WIND = "wind"
SOLAR = "solar"
INTERCONNECTOR = "interconnector"


@dataclasses.dataclass(frozen=True)
class PriceSteps:
    """Price steps offered (to sell) or bid (to buy) in one hour.

    Attributes
    ----------
    prices_aud_per_mwh : numpy.ndarray of float
        Price of each step, AUD/MWh.
    quantities_mw : numpy.ndarray of float
        Quantity of each step, MW (MWh over one hour).
    owners : numpy.ndarray of str
        Name of the participant that submitted each step.
    """

    prices_aud_per_mwh: FloatArray
    quantities_mw: FloatArray
    owners: StrArray

    def __post_init__(self) -> None:
        """Check that the arrays match and quantities are non-negative."""
        n_steps = len(self.prices_aud_per_mwh)
        if len(self.quantities_mw) != n_steps or len(self.owners) != n_steps:
            raise ValueError("prices, quantities and owners must match")
        if np.any(self.quantities_mw < 0):
            raise ValueError("quantities must be non-negative")
        if not np.all(np.isfinite(self.prices_aud_per_mwh)):
            raise ValueError("prices must be finite")

    @classmethod
    def empty(cls) -> PriceSteps:
        """Return a stack without any steps."""
        return cls(np.empty(0), np.empty(0), np.empty(0, dtype=np.str_))

    def __len__(self) -> int:
        """Return the number of price steps."""
        return len(self.prices_aud_per_mwh)


def combine(stacks: Sequence[PriceSteps]) -> PriceSteps:
    """Join several stacks of price steps into one.

    Parameters
    ----------
    stacks : sequence of PriceSteps
        Stacks to join, in order.

    Returns
    -------
    PriceSteps
        All steps of all stacks.
    """
    if not stacks:
        return PriceSteps.empty()
    return PriceSteps(
        prices_aud_per_mwh=np.concatenate(
            [stack.prices_aud_per_mwh for stack in stacks]
        ),
        quantities_mw=np.concatenate(
            [stack.quantities_mw for stack in stacks]
        ),
        owners=np.concatenate([stack.owners for stack in stacks]),
    )


@dataclasses.dataclass(frozen=True)
class ThermalBlock:
    """A block of thermal capacity offered along a rising price line.

    Attributes
    ----------
    name : str
        Identifier of the block.
    capacity_mw : float
        Capacity offered, MW.
    price_start_aud_per_mwh : float
        Offer price of the block's first MW, AUD/MWh.
    price_end_aud_per_mwh : float
        Offer price of the block's last MW, AUD/MWh.
    """

    name: str
    capacity_mw: float
    price_start_aud_per_mwh: float
    price_end_aud_per_mwh: float

    def __post_init__(self) -> None:
        """Check that capacity is positive and the price does not fall."""
        if self.capacity_mw <= 0:
            raise ValueError(f"{self.name}: capacity must be positive")
        if self.price_end_aud_per_mwh < self.price_start_aud_per_mwh:
            raise ValueError(f"{self.name}: offer price must not fall")


def thermal_offers(
    blocks: Sequence[ThermalBlock], steps_per_block: int
) -> PriceSteps:
    """Offer each thermal block in equal price steps.

    Each block is divided into ``steps_per_block`` equal steps, each
    offered at the block's price line at its midpoint, so the average
    offer price over the block is unchanged.

    Parameters
    ----------
    blocks : sequence of ThermalBlock
        Thermal offer stack, excluding must-run output.
    steps_per_block : int
        Number of steps per block, at least 1.

    Returns
    -------
    PriceSteps
        ``len(blocks) * steps_per_block`` offers.
    """
    if steps_per_block < 1:
        raise ValueError("steps_per_block must be at least 1")
    return combine([_block_offers(block, steps_per_block) for block in blocks])


def _block_offers(block: ThermalBlock, steps_per_block: int) -> PriceSteps:
    """Offers of one block in equal steps."""
    step_middles = (np.arange(steps_per_block) + 0.5) / steps_per_block
    prices = block.price_start_aud_per_mwh + step_middles * (
        block.price_end_aud_per_mwh - block.price_start_aud_per_mwh
    )
    quantities = np.full(steps_per_block, block.capacity_mw / steps_per_block)
    owners = np.full(steps_per_block, block.name)
    return PriceSteps(prices, quantities, owners)


def renewable_offers(
    wind_available_mw: float,
    solar_available_mw: float,
    wind_prices_aud_per_mwh: Sequence[float],
    solar_prices_aud_per_mwh: Sequence[float],
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: float,
) -> PriceSteps:
    """Offer wind and solar output in equal tranches along their curves.

    Each technology's available output is split into as many equal
    tranches as it has prices, each offered at its price, kept within
    the price floor and cap.

    Parameters
    ----------
    wind_available_mw, solar_available_mw : float
        Output that could be generated this hour, MW.
    wind_prices_aud_per_mwh, solar_prices_aud_per_mwh : sequence of float
        Offer price of each tranche, AUD/MWh.
    price_floor_aud_per_mwh, price_cap_aud_per_mwh : float
        Market price floor and cap this hour, AUD/MWh.

    Returns
    -------
    PriceSteps
        One offer per tranche, owned by ``"wind"`` or ``"solar"``.
    """
    parts = []
    for owner, available, curve in (
        (WIND, wind_available_mw, wind_prices_aud_per_mwh),
        (SOLAR, solar_available_mw, solar_prices_aud_per_mwh),
    ):
        n_steps = len(curve)
        parts.append(
            PriceSteps(
                np.clip(
                    np.asarray(curve, dtype=np.float64),
                    price_floor_aud_per_mwh,
                    price_cap_aud_per_mwh,
                ),
                np.full(n_steps, available / n_steps),
                np.full(n_steps, owner),
            )
        )
    return combine(parts)


def battery_steps(
    names: Sequence[str],
    charge_mw: FloatArray,
    discharge_mw: FloatArray,
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: float,
) -> tuple[PriceSteps, PriceSteps]:
    """Submit planned battery operation as a price taker.

    Discharging is offered at the price floor and charging is bid at
    the price cap, so the plan is accepted unless the price reaches
    the floor or the cap, where it shares pro rata with other steps at
    that price.

    Parameters
    ----------
    names : sequence of str
        Battery names.
    charge_mw, discharge_mw : numpy.ndarray of float
        Planned charging and discharging of each battery this hour, MW.
    price_floor_aud_per_mwh, price_cap_aud_per_mwh : float
        Market price floor and cap this hour, AUD/MWh.

    Returns
    -------
    offers : PriceSteps
        One discharge offer per battery.
    bids : PriceSteps
        One charging bid per battery.
    """
    owners = np.array(names, dtype=np.str_)
    offers = PriceSteps(
        np.full(len(owners), price_floor_aud_per_mwh),
        np.array(discharge_mw, dtype=np.float64),
        owners,
    )
    bids = PriceSteps(
        np.full(len(owners), price_cap_aud_per_mwh),
        np.array(charge_mw, dtype=np.float64),
        owners.copy(),
    )
    return offers, bids


@dataclasses.dataclass(frozen=True)
class InterconnectorLink:
    """Trade with the neighbouring region over the region's links.

    The links' limits change from hour to hour and are part of the
    hourly inputs; the link itself is described by its price margins
    and a factor on those limits.

    Attributes
    ----------
    import_margin_aud_per_mwh : float
        Amount by which the regional price must exceed the
        neighbour's price for electricity to be imported, AUD/MWh.
    export_margin_aud_per_mwh : float
        Amount by which the regional price must fall below the
        neighbour's price for electricity to be exported, AUD/MWh.
    limit_scale : float
        Factor applied to the hourly import and export limits.
    """

    import_margin_aud_per_mwh: float
    export_margin_aud_per_mwh: float
    limit_scale: float

    def __post_init__(self) -> None:
        """Check that the limit factor is non-negative."""
        if self.limit_scale < 0:
            raise ValueError("limit_scale must be non-negative")


def interconnector_steps(
    link: InterconnectorLink,
    neighbour_price_aud_per_mwh: float,
    import_limit_mw: float,
    export_limit_mw: float,
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: float,
) -> tuple[PriceSteps, PriceSteps]:
    """Offer imports and bid for exports at the neighbour's price.

    Imports are offered at the neighbour's price plus the import
    margin, up to this hour's import limit, and exports are bid at the
    neighbour's price minus the export margin, up to this hour's
    export limit. Both prices are kept within the price floor and cap.

    Parameters
    ----------
    link : InterconnectorLink
        Price margins and limit factor of the link.
    neighbour_price_aud_per_mwh : float
        Neighbouring region's price this hour, AUD/MWh.
    import_limit_mw, export_limit_mw : float
        Limits on flow into and out of the region this hour, MW.
    price_floor_aud_per_mwh, price_cap_aud_per_mwh : float
        Market price floor and cap this hour, AUD/MWh.

    Returns
    -------
    offers : PriceSteps
        One import offer.
    bids : PriceSteps
        One export bid.
    """
    limits = (price_floor_aud_per_mwh, price_cap_aud_per_mwh)
    owner = np.array([INTERCONNECTOR], dtype=np.str_)
    import_price = np.clip(
        neighbour_price_aud_per_mwh + link.import_margin_aud_per_mwh, *limits
    )
    export_price = np.clip(
        neighbour_price_aud_per_mwh - link.export_margin_aud_per_mwh, *limits
    )
    offers = PriceSteps(
        np.array([import_price]),
        np.array([link.limit_scale * max(import_limit_mw, 0.0)]),
        owner,
    )
    bids = PriceSteps(
        np.array([export_price]),
        np.array([link.limit_scale * max(export_limit_mw, 0.0)]),
        owner.copy(),
    )
    return offers, bids


def scaled(steps: PriceSteps, factor: float) -> PriceSteps:
    """Return the steps with every quantity multiplied by ``factor``.

    Parameters
    ----------
    steps : PriceSteps
        Offers or bids.
    factor : float
        Non-negative factor applied to every quantity.

    Returns
    -------
    PriceSteps
    """
    if factor < 0:
        raise ValueError("factor must be non-negative")
    return PriceSteps(
        steps.prices_aud_per_mwh, steps.quantities_mw * factor, steps.owners
    )


def shifted(
    steps: PriceSteps,
    shift_aud_per_mwh: float,
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: float,
) -> PriceSteps:
    """Return the steps with every price moved by the same amount.

    Parameters
    ----------
    steps : PriceSteps
        Offers or bids.
    shift_aud_per_mwh : float
        Amount added to every price, AUD/MWh.
    price_floor_aud_per_mwh, price_cap_aud_per_mwh : float
        Market price floor and cap, AUD/MWh; shifted prices are kept
        within them.

    Returns
    -------
    PriceSteps
    """
    return PriceSteps(
        np.clip(
            steps.prices_aud_per_mwh + shift_aud_per_mwh,
            price_floor_aud_per_mwh,
            price_cap_aud_per_mwh,
        ),
        steps.quantities_mw,
        steps.owners,
    )


def moved_horizontally(steps: PriceSteps, shift_mw: float) -> PriceSteps:
    """Return the stack moved horizontally by ``shift_mw``.

    A positive shift adds that much capacity at the lowest offer price
    and withdraws as much from the most expensive offers, so the total
    offered is unchanged. A negative shift withdraws capacity from the
    cheapest offers. Either way, the offer price at each point of the
    stack becomes the price offered ``shift_mw`` further down (or up)
    before.

    Parameters
    ----------
    steps : PriceSteps
        Offers of one participant group.
    shift_mw : float
        Horizontal shift, MW.

    Returns
    -------
    PriceSteps
        Steps in rising price order.
    """
    if shift_mw == 0 or len(steps) == 0:
        return steps
    order = np.argsort(steps.prices_aud_per_mwh, kind="stable")
    prices = steps.prices_aud_per_mwh[order]
    quantities = steps.quantities_mw[order]
    owners = steps.owners[order]
    if shift_mw > 0:
        prices = np.r_[prices[0], prices]
        quantities = np.r_[
            shift_mw, _withdrawn(quantities[::-1], shift_mw)[::-1]
        ]
        owners = np.concatenate([owners[:1], owners])
    else:
        quantities = _withdrawn(quantities, -shift_mw)
    return PriceSteps(prices, quantities, owners)


def _withdrawn(quantities: FloatArray, amount_mw: float) -> FloatArray:
    """Remove ``amount_mw`` from the first steps onwards."""
    before = np.cumsum(quantities) - quantities
    kept: FloatArray = np.clip(
        quantities - (amount_mw - before), 0.0, quantities
    )
    return np.where(before >= amount_mw, quantities, kept)


def with_owners_scaled(
    steps: PriceSteps, factors: Mapping[str, float]
) -> PriceSteps:
    """Return the steps with some owners' quantities multiplied.

    Parameters
    ----------
    steps : PriceSteps
        Offers or bids.
    factors : mapping of str to float
        Non-negative factor for each owner whose steps change; zero
        removes the owner's steps. Other owners' steps are kept.

    Returns
    -------
    PriceSteps
        The changed steps.
    """
    if any(factor < 0 for factor in factors.values()):
        raise ValueError("factors must be non-negative")
    multiplier = np.array(
        [factors.get(str(owner), 1.0) for owner in steps.owners],
        dtype=np.float64,
    )
    keep = multiplier > 0
    return PriceSteps(
        steps.prices_aud_per_mwh[keep],
        steps.quantities_mw[keep] * multiplier[keep],
        steps.owners[keep],
    )


def without_owners(steps: PriceSteps, owners: Sequence[str]) -> PriceSteps:
    """Return the price steps not submitted by any of ``owners``.

    Parameters
    ----------
    steps : PriceSteps
        Offers or bids.
    owners : sequence of str
        Participants whose steps are removed.

    Returns
    -------
    PriceSteps
        The remaining steps.
    """
    keep = ~np.isin(steps.owners, np.array(owners, dtype=np.str_))
    return PriceSteps(
        steps.prices_aud_per_mwh[keep],
        steps.quantities_mw[keep],
        steps.owners[keep],
    )
