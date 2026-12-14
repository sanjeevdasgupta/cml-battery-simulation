"""Schematic of how offers and bids set the price, with and without batteries.

The figure explains the price setting the simulation uses (see
``batsim.market``): offers are sorted by price, and the last offer
needed to meet demand sets the price. Batteries self-schedule the plan
of a competitive fleet, so their steps sit at the floor or the cap:
they move the curves but rarely set the price. The figure has two
panels:

- Midday: batteries charge, which adds a bid to buy at the price cap;
  demand shifts right and the price rises.
- Evening: batteries discharge, which adds an offer at the price floor;
  supply shifts right and the price falls.

Quantities are illustrative. The mix of offer prices follows the South
Australian offer data in ``data/processed/``: about 40% of wind and
solar volume at the floor and most of the rest between the floor and
zero, with solar's surplus volume at the cap; about 15% of thermal
volume at or below zero and over half near the cap.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from batsim.evaluation.figures import (
    LIGHT,
    TEXT,
    TEXT_MUTED,
    TEXT_SCALE,
    clean_axes,
    figure_style,
    finish_figure,
    save_figure,
)

Offer = tuple[str, float, float]
"""One price step: technology, quantity in MW and price in AUD/MWh."""

PRICE_FLOOR = -1000.0
"""Market price floor, AUD/MWh, as in ``config/base.yaml``."""
PRICE_CAP = 20300.0
"""Market price cap for 2025-26, AUD/MWh, as in ``config/base.yaml``."""

TECHNOLOGY_COLOURS = {
    "Solar": "#d9a441",
    "Wind": "#5b8fb9",
    "Battery": "#8e6bb0",
    "Thermal": "#8a8a8a",
}
"""Colour of each technology's offers."""
BATTERY = TECHNOLOGY_COLOURS["Battery"]

THERMAL: tuple[Offer, ...] = (
    ("Thermal", 200, 0),
    ("Thermal", 80, 60),
    ("Thermal", 160, 180),
    ("Thermal", 120, 600),
    ("Thermal", 40, 3000),
    ("Thermal", 700, PRICE_CAP),
)
"""Illustrative thermal offers, shared by both panels."""
MIDDAY: tuple[Offer, ...] = (
    ("Solar", 650, PRICE_FLOOR),
    ("Wind", 250, PRICE_FLOOR),
    ("Solar", 350, -500),
    ("Wind", 250, -400),
    ("Solar", 300, -60),
    ("Wind", 150, -30),
    *THERMAL,
    ("Solar", 300, PRICE_CAP),
)
"""Illustrative offers at midday."""
EVENING: tuple[Offer, ...] = (
    ("Wind", 300, PRICE_FLOOR),
    ("Wind", 300, -400),
    ("Wind", 150, -30),
    *THERMAL,
)
"""Illustrative offers in the evening, without batteries."""

MIDDAY_LOAD_MW = 1350.0
CHARGE_MW = 400.0
EVENING_LOAD_MW = 1350.0
DISCHARGE_MW = 350.0

FILE_NAME = "fig0_bidding_schematic"
"""Name the schematic's file is saved under, after the prefix."""


def bidding_schematic() -> Figure:
    """Draw the schematic of price setting with and without batteries.

    Returns
    -------
    matplotlib.figure.Figure
        A midday panel, where charging shifts demand, and an evening
        panel, where discharging shifts supply.
    """
    with figure_style():
        fig, axes = plt.subplots(1, 2, figsize=(13, 7.0), sharey=True)
        _midday_panel(axes[0])
        _evening_panel(axes[1])
        axes[0].set_ylabel("Offer or bid price (AUD/MWh)")
        handles: list[Patch | Line2D] = [
            Patch(
                color=colour,
                label="Battery offer or bid"
                if name == "Battery"
                else f"{name} offer",
            )
            for name, colour in TECHNOLOGY_COLOURS.items()
        ]
        handles += [
            Line2D([], [], color=TEXT, lw=1.4, label="With batteries"),
            Line2D(
                [],
                [],
                color=TEXT_MUTED,
                lw=1.6,
                ls=(0, (3, 2)),
                label="Without batteries",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.01, 0.935),
            ncol=len(handles),
            frameon=False,
        )
        finish_figure(
            fig,
            "The price is set where demand meets the stack of offers; "
            "batteries move demand at midday and supply in the evening",
            "Schematic with illustrative quantities; the price axis is "
            "compressed above 100 and below −100 AUD/MWh. Offers are "
            "sorted by price and the last offer needed to meet demand sets "
            "the price. The mix of offer prices follows the South "
            "Australian offer data: about 40% of wind and solar volume at "
            "the floor and most of the rest between the floor and zero; "
            "about 15% of thermal volume at or below zero and over half "
            "near the cap. As in the simulation, batteries self-schedule "
            "the plan of a competitive fleet: they offer their planned "
            "discharge at the floor and bid their planned charging at the "
            "cap, so they shift the curves but rarely set the price. Adding "
            "them shifts "
            "demand right at midday and supply right in the evening. Floor "
            f"{_number(PRICE_FLOOR)} and cap {_number(PRICE_CAP)} AUD/MWh "
            "(2025–26).",
            top=0.88,
            bottom=0.12,
        )
    return fig


def save_schematic(folder: Path, prefix: str, bare: bool = False) -> Path:
    """Draw the schematic and save it as a PNG file.

    Parameters
    ----------
    folder : pathlib.Path
        Output folder, created if missing.
    prefix : str
        Prefix of the file name.
    bare : bool, default False
        Leave out the headline and the footnote (see
        :func:`batsim.evaluation.figures.save_figure`).

    Returns
    -------
    pathlib.Path
        The file written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}_{FILE_NAME}.png"
    save_figure(bidding_schematic(), path, bare)
    return path


def clearing_price(offers: Sequence[Offer], demand_mw: float) -> float:
    """Return the price of the offer that serves the last MW of demand.

    Parameters
    ----------
    offers : sequence of Offer
        Offers in any order.
    demand_mw : float
        Demand to meet, MW.

    Returns
    -------
    float
        Clearing price, AUD/MWh; the price cap if the offers fall short.
    """
    for left, (_, mw, price) in _stack(offers):
        if left + mw >= demand_mw:
            return price
    return PRICE_CAP


def _midday_panel(ax: Axes) -> None:
    """Draw midday: the charging bid at the cap shifts demand right."""
    load, charged = MIDDAY_LOAD_MW, MIDDAY_LOAD_MW + CHARGE_MW
    low = 1.35 * PRICE_FLOOR
    _draw_offers(ax, MIDDAY)
    ax.plot(
        [load, load],
        [low, PRICE_CAP],
        color=TEXT_MUTED,
        lw=1.4,
        ls=(0, (4, 2)),
        zorder=4,
    )
    ax.plot(
        [load, charged],
        [PRICE_CAP, PRICE_CAP],
        color=BATTERY,
        lw=5,
        solid_capstyle="butt",
        zorder=5,
    )
    ax.plot([charged, charged], [low, PRICE_CAP], color=TEXT, lw=1.4, zorder=4)
    _shift_arrow(ax, load + 20, charged - 20, 2500)
    ax.text(
        load - 40,
        4500,
        "batteries charging\nadd to demand:\ndemand shifts right",
        ha="right",
        va="center",
        fontsize=8 * TEXT_SCALE,
        color=BATTERY,
    )
    ax.text(
        charged + 30,
        200,
        "Demand with\nbatteries",
        fontsize=8 * TEXT_SCALE,
        va="center",
    )
    ax.text(
        load - 30,
        200,
        "Demand without\nbatteries",
        fontsize=8 * TEXT_SCALE,
        va="center",
        ha="right",
        color=TEXT_MUTED,
    )
    _equilibrium(
        ax,
        charged,
        clearing_price(MIDDAY, charged),
        TEXT,
        "with batteries",
        (40, 40),
    )
    _equilibrium(
        ax,
        load,
        clearing_price(MIDDAY, load),
        TEXT_MUTED,
        "without",
        (-40, 45),
    )
    _frame(ax, "Midday: batteries charge", 3900)


def _evening_panel(ax: Axes) -> None:
    """Draw evening: the discharge offer at the floor shifts supply right."""
    load = EVENING_LOAD_MW
    with_batteries = (("Battery", DISCHARGE_MW, PRICE_FLOOR), *EVENING)
    _draw_offers(ax, with_batteries)
    _draw_offers(ax, EVENING, colour=TEXT_MUTED)
    ax.plot(
        [load, load],
        [1.35 * PRICE_FLOOR, 1.6 * PRICE_CAP],
        color=TEXT,
        lw=1.4,
        zorder=4,
    )
    ax.text(
        load + 30,
        7000,
        "Demand",
        fontsize=8 * TEXT_SCALE,
        va="center",
        ha="left",
    )
    # From where the first wind step starts without to where it starts with.
    start = float(EVENING[0][1])
    _shift_arrow(ax, start, start + DISCHARGE_MW, -260)
    ax.text(
        15,
        -180,
        "batteries discharging\nadd to supply:\nsupply shifts right",
        ha="left",
        va="bottom",
        fontsize=8 * TEXT_SCALE,
        color=BATTERY,
    )
    _equilibrium(
        ax,
        load,
        clearing_price(with_batteries, load),
        TEXT,
        "with batteries",
        (40, -10),
    )
    _equilibrium(
        ax,
        load,
        clearing_price(EVENING, load),
        TEXT_MUTED,
        "without",
        (-40, 0),
    )
    _frame(ax, "Evening: batteries discharge", 2600)


def _stack(offers: Sequence[Offer]) -> list[tuple[float, Offer]]:
    """Sort offers by price and return each with its left edge in MW."""
    ordered = sorted(offers, key=lambda offer: offer[2])
    edges = np.cumsum([0.0, *(offer[1] for offer in ordered[:-1])])
    return [
        (float(edge), offer)
        for edge, offer in zip(edges, ordered, strict=True)
    ]


def _draw_offers(
    ax: Axes, offers: Sequence[Offer], colour: str | None = None
) -> None:
    """Draw an offer stack: solid and coloured, or dashed in one colour."""
    placed = _stack(offers)
    dashes = (0, (3, 2)) if colour else "-"
    for k, (left, (name, mw, price)) in enumerate(placed):
        ax.plot(
            [left, left + mw],
            [price, price],
            color=colour or TECHNOLOGY_COLOURS[name],
            lw=1.6 if colour else 5,
            ls=dashes,
            solid_capstyle="butt",
            zorder=3,
        )
        if k + 1 < len(placed):
            following = placed[k + 1][1][2]
            ax.plot(
                [left + mw] * 2,
                [price, following],
                color=colour or LIGHT,
                lw=0.8,
                ls=dashes,
                zorder=2,
            )


def _shift_arrow(ax: Axes, start: float, end: float, price: float) -> None:
    """Draw a battery-coloured arrow along the quantity axis."""
    ax.annotate(
        "",
        xy=(end, price),
        xytext=(start, price),
        arrowprops={"arrowstyle": "->", "color": BATTERY},
    )


def _equilibrium(
    ax: Axes,
    quantity: float,
    price: float,
    colour: str,
    label: str,
    offset: tuple[float, float],
) -> None:
    """Mark an equilibrium and label it with its price."""
    ax.scatter(
        quantity,
        price,
        s=70,
        color=colour,
        edgecolor="white",
        lw=1.5,
        zorder=6,
    )
    ax.annotate(
        f"{label}: {_dollars(price)}",
        (quantity, price),
        xytext=offset,
        textcoords="offset points",
        ha="left" if offset[0] > 0 else "right",
        va="center",
        fontsize=8.5 * TEXT_SCALE,
        color=colour,
        arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.8},
    )


def _frame(ax: Axes, title: str, max_mw: float) -> None:
    """Set the compressed price axis, the quantity axis and the title."""
    ax.set_yscale("symlog", linthresh=100, linscale=1.2)
    ax.set_ylim(1.35 * PRICE_FLOOR, 1.6 * PRICE_CAP)
    ax.set_yticks(
        [PRICE_FLOOR, -100, 0, 100, 1000, PRICE_CAP],
        [
            f"{_number(PRICE_FLOOR)} (floor)",
            _number(-100),
            "0",
            "100",
            "1,000",
            f"{_number(PRICE_CAP)} (cap)",
        ],
    )
    ax.set_xlim(0, max_mw)
    ax.set_xlabel("Quantity offered or bid (MW), cumulative")
    ax.set_title(title, loc="left")
    clean_axes(ax, "y")
    ax.tick_params(axis="y", colors=TEXT_MUTED)


def _number(value: float) -> str:
    """Format a whole number with thousands separators and a true minus."""
    return f"{value:,.0f}".replace("-", "−")


def _dollars(price: float) -> str:
    """Format a price as dollars per MWh, such as ``"−$60/MWh"``."""
    sign = "−" if price < 0 else ""
    return f"{sign}${abs(price):,.0f}/MWh"
