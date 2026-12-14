"""Figures of the study's results.

Six figures, each built from the result files the study's scripts
write (see ``scripts/run_montecarlo.py`` and
``scripts/run_group_and_marginal.py``):

1. Relative bias of every estimator in every scenario.
2. Coverage of their 95% intervals, in the same layout.
3. In the deep-dive scenario: bias against noise, as a share of the
   true effect.
4. In the deep-dive scenario: errors against the short-run and the
   long-run true effect.
5. Marginal effects: what the next 100 MW of storage adds, against
   two quantities the data identify.
6. Group effects: each battery group's direct and total effect against
   the fleet effect.

The deep-dive scenario is S6, the scenario closest to the real market.
Every figure shares one style: grey panels with white grid lines,
muted colours, a headline that states the finding and a footnote that
says what is shown. The headlines describe the results of the run of
12 December 2026 and need checking against any new run.
"""

from __future__ import annotations

import dataclasses
import json
import textwrap
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.typing import RcKeyType

from batsim.evaluation.labels import (
    DEEP_DIVE,
    ESTIMATORS,
    EXACT,
    SCENARIOS,
    battery_mw,
    estimator_label,
    group_label,
)

ESTIMATOR_LABELS = {
    estimator: estimator_label(estimator, pad=True) for estimator in ESTIMATORS
}
"""Estimators shown, in order, with labels whose names line up."""
NOISY = "switchback"
"""Estimator whose spread is drawn beyond the axes (E5)."""

PRIMARY = (
    ("Solar capture price", "solar_capture_price"),
    ("Curtailment", "mean_curtailment"),
    (
        "Renewable revenue per MWh available",
        "renewable_revenue_per_mwh_available",
    ),
)
"""Primary outcomes in the overviews. The wind capture price is left
out: its true effect is close to zero, so relative bias is not
meaningful."""
EVENING_PEAK = ("Evening peak price", "evening_peak_price")
"""Secondary outcome added to the short- against long-run figure."""
BENEFITS = (
    ("Solar capture price", "solar_capture_price", 1.0, "AUD/MWh"),
    ("Curtailment avoided", "mean_curtailment", -1.0, "MW"),
)
"""Outcomes of figures 5 and 6: title, name, the sign that makes a
benefit positive, and unit."""

TEXT = "#191919"
TEXT_MUTED = "#666666"
LIGHT = "#b8b8b8"
GRID = "#e8e8e8"
PANEL = "#f5f5f5"
GOOD_BAND = "#dcebdd"
HIGHLIGHT = "#1f6fd1"
LONG_RUN = "#e8692a"
BIAS = "#4a4a4a"
NOISE = "#9fb6cf"
PROXY_A = "#7f9cbf"
PROXY_B = "#c08a5b"
GROUP_SHADES = ("#c9d6e4", "#8eabc8", "#4f739a")

TEXT_SCALE = 1.5
"""Factor on every text size: the figures are drawn about twice as wide
as they are printed."""


def installed_fonts(families: Sequence[str]) -> list[str]:
    """Return the font families that matplotlib can find, in order.

    Listing only installed fonts keeps matplotlib from warning about
    the missing ones each time it lays out text.

    Parameters
    ----------
    families : sequence of str
        Font family names, most wanted first.

    Returns
    -------
    list of str
        The installed families among them; all of them if none is
        installed, so that matplotlib falls back to its default.
    """
    names = {font.name for font in font_manager.fontManager.ttflist}
    return [family for family in families if family in names] or list(families)


STYLE: dict[RcKeyType, Any] = {
    "font.size": 9 * TEXT_SCALE,
    # Times, to match the paper's text: Times New Roman where installed
    # (macOS, Windows), else STIX, a Times design that ships with
    # matplotlib. The fonts are named rather than set through the generic
    # "serif" family, which matplotlib resolves again when a figure is
    # saved, after these settings have been reset.
    "font.family": installed_fonts(["Times New Roman", "STIXGeneral"]),
    "mathtext.fontset": "stix",
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_MUTED,
    "axes.titlesize": 10 * TEXT_SCALE,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
}
"""Matplotlib settings shared by every figure."""
DPI = 200
"""Resolution of the saved figures."""
FOOTNOTE_CHARS = round(215 / TEXT_SCALE)
"""Characters per footnote line at the figures' width."""
LINE_SPACING = 1.0
"""Spacing of the lines of multi-line labels, as a multiple of the font
size (matplotlib's default is 1.2)."""
GAP_POINTS = 10.0
"""Space between the panels and the headline, legends and footnote."""
MIN_PANEL_HEIGHT = 0.2
"""Least share of the figure's height left to the panels' plotting area."""
HEADLINE_ID = "headline"
FOOTNOTE_ID = "footnote"
"""Ids of the headline and footnote, so that they can be left out."""
RELATIVE_CUT = 150.0
"""Relative bias and error beyond this percentage are drawn cut."""
ACCEPTABLE_BIAS = 10.0
"""Relative bias within this percentage is shaded as acceptable."""

DEEP_DIVE_LABEL = "S6 (closest to the real market)"
DEEP_DIVE_NOTE = (
    "S6 = the scenario closest to the real market: outages, price "
    "shocks, thermal offers responding to batteries, reserves and real "
    "forecasts combined."
)

GROUP_ROWS = (
    ("Fleet effect", "whole fleet removed at once"),
    (
        "Sum of direct effects",
        "each group removed alone, other\ngroups keep their plans\n"
        "(measurable from data with E4)",
    ),
    (
        "Sum of total effects",
        "each group removed alone, rest of\nthe market adapts: other "
        "batteries\nre-plan, thermal offers respond\n(needs a model)",
    ),
)
"""Bold name and description of each bar in figure 6."""


@dataclasses.dataclass(frozen=True)
class StudyResults:
    """Result tables the figures are built from.

    Attributes
    ----------
    summary : pandas.DataFrame
        Performance summary of the main study, all scenarios, with a
        ``scenario`` column.
    replications : pandas.DataFrame
        Every replication of the main study in the deep-dive scenario.
    fleet_scaling : pandas.DataFrame
        Fleet-scaling summary in the deep-dive scenario.
    group_effects : pandas.DataFrame
        Group-effect summary in the deep-dive scenario.
    battery_mw : dict of str to float
        Power of each battery group in MW, in the calibrated order.
    """

    summary: pd.DataFrame
    replications: pd.DataFrame
    fleet_scaling: pd.DataFrame
    group_effects: pd.DataFrame
    battery_mw: dict[str, float]


def load_results(
    folder: Path, run: str, extensions_run: str | None = None
) -> StudyResults:
    """Read the result files of one run.

    Parameters
    ----------
    folder : pathlib.Path
        Folder with the result files.
    run : str
        Prefix shared by the run's files, such as
        ``"2026-12-12_base"``.
    extensions_run : str, optional
        Prefix of the group-effect and fleet-scaling files, when they
        come from a separate run; by default ``run``.

    Returns
    -------
    StudyResults
        The tables the figures need.
    """
    summary = pd.concat(
        [
            pd.read_csv(folder / f"{run}_{scenario}_summary.csv").assign(
                scenario=scenario
            )
            for scenario in SCENARIOS
        ],
        ignore_index=True,
    )
    prefix = folder / f"{run}_{DEEP_DIVE}"
    extensions = folder / f"{extensions_run or run}_{DEEP_DIVE}"
    metadata = json.loads(
        Path(f"{extensions}_group_and_marginal_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    return StudyResults(
        summary=summary,
        replications=pd.read_csv(f"{prefix}_replications.csv"),
        fleet_scaling=pd.read_csv(f"{extensions}_fleet_scaling_summary.csv"),
        group_effects=pd.read_csv(f"{extensions}_group_effects_summary.csv"),
        battery_mw=battery_mw(metadata),
    )


def bias_overview(results: StudyResults) -> Figure:
    """Draw figure 1: relative bias in every scenario.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per primary outcome.
    """
    wind = _true_effect(results.summary, "wind_capture_price", "S0")
    with figure_style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 6.2), sharey=True)
        for ax, (title, outcome) in zip(axes, PRIMARY, strict=True):
            _range_panel(
                ax,
                100 * _by_scenario(results.summary, outcome, "relative_bias"),
                (-RELATIVE_CUT, RELATIVE_CUT),
                (-ACCEPTABLE_BIAS, ACCEPTABLE_BIAS),
                "Relative bias (%)",
                reference=0.0,
            )
            ax.set_title(title, loc="left")
        _legend(fig, axes[0], columns=2)
        finish_figure(
            fig,
            "Only E4 recovers the fleet effect everywhere; E3a comes "
            "closest without bid data",
            "Bias as a share of the true short-run effect, 100 "
            "replications per scenario. Grey bar: range across the "
            f"{len(SCENARIOS)} scenarios; arrows: values beyond "
            f"±{RELATIVE_CUT:.0f}%. Green band: within "
            f"±{ACCEPTABLE_BIAS:.0f}%. Wind capture price is left out: "
            f"its true effect is close to zero ({wind:.1f} AUD/MWh in "
            "S0), so relative bias is not meaningful. " + DEEP_DIVE_NOTE,
            top=0.9,
        )
    return fig


def coverage_overview(results: StudyResults) -> Figure:
    """Draw figure 2: coverage of the 95% intervals in every scenario.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per primary outcome.
    """
    with figure_style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 6.2), sharey=True)
        for ax, (title, outcome) in zip(axes, PRIMARY, strict=True):
            _range_panel(
                ax,
                100 * _by_scenario(results.summary, outcome, "coverage"),
                (0.0, 100.0),
                (90.0, 100.0),
                "Coverage of 95% intervals (%)",
                reference=95.0,
            )
            ax.set_title(title, loc="left")
        _legend(fig, axes[0], columns=2)
        finish_figure(
            fig,
            "Intervals only hold where there is no bias: E5 is close to "
            "95%, E3a falls short, E1 and E2 rarely cover the truth",
            "Share of 100 replications whose interval contains the true "
            "short-run effect. Vertical line: the 95% target; Monte Carlo "
            "standard error about 2 points. E4 is exact with zero "
            "standard error, so its 100% is trivial. " + DEEP_DIVE_NOTE,
            top=0.9,
        )
    return fig


def bias_and_noise(results: StudyResults) -> Figure:
    """Draw figure 3: bias against noise in the deep-dive scenario.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per primary outcome, errors as a share of the true
        effect.
    """
    with figure_style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 6.2), sharey=True)
        for ax, (title, outcome) in zip(axes, PRIMARY, strict=True):
            rows = _scenario_rows(results.summary, outcome, DEEP_DIVE)
            truth = rows["mean_true_effect"].astype(float)[EXACT]
            bars = (
                (-0.19, rows["bias"].abs(), BIAS, "Systematic error: |bias|"),
                (
                    0.19,
                    rows["error_sd"],
                    NOISE,
                    "Random error: spread of the error (SD)",
                ),
            )
            for offset, errors, colour, label in bars:
                _cut_bars(
                    ax,
                    100 * errors.to_numpy(dtype=float) / abs(truth),
                    offset,
                    colour,
                    label,
                )
            _estimator_axis(ax)
            ax.set_xlim(0, RELATIVE_CUT + 18)
            ax.set_xticks(np.arange(0, RELATIVE_CUT + 1, 25))
            ax.set_xlabel("% of the true effect")
            short = title.replace(" per MWh available", "")
            ax.set_title(
                f"{short}\n(true effect {_signed(truth, 1)})", loc="left"
            )
            clean_axes(ax, "x")
        _legend(fig, axes[0], columns=2)
        finish_figure(
            fig,
            "S6: on prices, E1 and E2 err mainly through bias, E5 only "
            "through noise; E3a has some of both",
            "Errors against the short-run truth over 100 replications, as "
            "a share of the true effect (AUD/MWh for capture price and "
            "revenue, MW for curtailment). Bars longer than "
            f"{RELATIVE_CUT:.0f}% are drawn broken; the number beside "
            "them gives their full length. " + DEEP_DIVE_NOTE,
            top=0.9,
        )
    return fig


def short_vs_long_run(results: StudyResults) -> Figure:
    """Draw figure 4: errors against the short- and long-run truth.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per primary outcome and the evening peak price, in
        the deep-dive scenario.
    """
    outcomes = (*PRIMARY, EVENING_PEAK)
    with figure_style():
        fig, axes = plt.subplots(1, 4, figsize=(15, 6.4), sharey=True)
        for ax, (title, outcome) in zip(axes, outcomes, strict=True):
            truth = _error_spread_panel(ax, results.replications, outcome)
            short = title.replace(" per MWh available", "")
            ax.set_title(
                f"{short}\n(short-run effect {_signed(truth, 1)})", loc="left"
            )
        _legend(fig, axes[0], columns=3)
        finish_figure(
            fig,
            "S6: for renewable integration the short and long run barely "
            "differ; for the evening peak, E4 misses the long run",
            "Dot: mean error over 100 replications; grey bar: 5th to 95th "
            "percentile. E5's spread (dashed) runs past the axis, so its "
            "range is printed beside it. Units: AUD/MWh, curtailment in "
            "MW. " + DEEP_DIVE_NOTE,
            top=0.9,
        )
    return fig


def marginal_effects(results: StudyResults) -> Figure:
    """Draw figure 5: what the next 100 MW adds against two proxies.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per outcome in ``BENEFITS``, effects per 100 MW
        against fleet size.
    """
    exact = results.fleet_scaling[results.fleet_scaling["estimator"] == EXACT]
    fleet_mw = sum(results.battery_mw.values())
    with figure_style():
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
        for ax, (title, outcome, sign, unit) in zip(
            axes, BENEFITS, strict=True
        ):
            rows = exact[exact["outcome"] == outcome]
            truth = _fleet_line(rows, sign, "average", "marginal")
            proxy_a = _fleet_line(rows, sign, "average", "average")
            proxy_b = _fleet_line(
                rows, sign, "direct_marginal", "direct_marginal"
            )
            _marginal_panel(
                ax,
                [
                    (proxy_a, PROXY_A, 2.0, "Proxy A:\nfleet average"),
                    (
                        proxy_b,
                        PROXY_B,
                        2.0,
                        "Proxy B:\ntoday's schedule\nscaled up",
                    ),
                    (
                        truth,
                        TEXT,
                        3.2,
                        "True value:\nlarger fleet,\nall re-plan",
                    ),
                ],
            )
            ratio_a = proxy_a.loc[1.0] / truth.loc[1.0]
            ratio_b = proxy_b.loc[1.0] / truth.loc[1.0]
            ax.annotate(
                f"At today's fleet: proxy A is {ratio_a:.1f}×,\n"
                f"proxy B {ratio_b:.1f}× the true value",
                xy=(1.0, truth.loc[1.0]),
                xytext=(1.12, 1.05 * max(proxy_a.loc[1.0], proxy_b.loc[1.0])),
                fontsize=8 * TEXT_SCALE,
                color=TEXT_MUTED,
                arrowprops={"arrowstyle": "-", "color": TEXT_MUTED, "lw": 0.8},
            )
            ax.set_xlabel(
                f"Fleet size, as a multiple of today's {fleet_mw:,.0f} MW"
            )
            ax.set_title(f"{title} ({unit} per 100 MW of storage)", loc="left")
        finish_figure(
            fig,
            "The fleet average (A) overstates what the next battery adds, "
            "increasingly as the fleet grows; proxy B is closer but can "
            "err either way",
            "S6, mean over 100 replications. Effects per 100 MW of "
            "storage. Both proxies are measured exactly from data by "
            "bid-based re-clearing (E4); neither lets batteries re-plan. "
            + DEEP_DIVE_NOTE,
            top=0.93,
        )
    return fig


def group_effects(results: StudyResults) -> Figure:
    """Draw figure 6: group effects against the fleet effect.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per outcome in ``BENEFITS``, with the fleet effect
        and the sums of the groups' direct and total effects.
    """
    groups = results.group_effects[results.group_effects["estimator"] == EXACT]
    adapted: dict[str, float] = {}
    with figure_style():
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True)
        for ax, (title, outcome, sign, unit) in zip(
            axes, BENEFITS, strict=True
        ):
            fleet = sign * _true_effect(results.summary, outcome, DEEP_DIVE)
            adapted[unit] = sign * _true_effect(
                results.summary, outcome, DEEP_DIVE, "long_run"
            )
            rows = groups[groups["outcome"] == outcome]
            segments = [
                [
                    sign
                    * float(
                        rows.loc[
                            (rows["battery"] == battery)
                            & (rows["target"] == target),
                            "mean_true_effect",
                        ].iloc[0]
                    )
                    for battery in results.battery_mw
                ]
                for target in ("direct", "total")
            ]
            _group_panel(ax, fleet, segments)
            ax.set_xlabel(unit)
            ax.set_title(title, loc="left")
        _group_row_labels(axes[0])
        handles = [Rectangle((0, 0), 1, 1, color=c) for c in GROUP_SHADES]
        fig.legend(
            handles,
            [
                f"Group {group_label(name)} ({mw:,.0f} MW)"
                for name, mw in results.battery_mw.items()
            ],
            loc="upper left",
            bbox_to_anchor=(0.01, 0.94),
            ncol=len(handles),
            frameon=False,
            title="Battery groups by storage duration:",
            title_fontsize=8.5 * TEXT_SCALE,
            alignment="left",
        )
        adapted_text = " and ".join(
            f"{value:.1f} {unit}" for unit, value in adapted.items()
        )
        finish_figure(
            fig,
            "Once the rest of the market adapts, the battery groups' "
            "separate effects add up to well below the fleet effect",
            "S6, mean over 100 replications. Each segment is one group's "
            "effect when it alone is removed; the dashed line marks the "
            "fleet effect. The fleet effect and the direct effects hold "
            "all other behaviour fixed (with the rest of the market "
            f"adapting, the fleet effect is {adapted_text}). "
            + DEEP_DIVE_NOTE,
            top=0.87,
            left=0.13,
        )
    return fig


FIGURES: dict[str, Callable[[StudyResults], Figure]] = {
    "fig1_bias_overview": bias_overview,
    "fig2_coverage_overview": coverage_overview,
    "fig3_s6_bias_and_noise": bias_and_noise,
    "fig4_s6_short_vs_long_run": short_vs_long_run,
    "fig5_s6_marginal_effects": marginal_effects,
    "fig6_s6_group_effects": group_effects,
}
"""Every figure, by the name its file is saved under."""


def save_figure(fig: Figure, path: Path, bare: bool = False) -> None:
    """Save a figure as a PNG file, optionally without its annotations.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save; it is closed afterwards.
    path : pathlib.Path
        File to write.
    bare : bool, default False
        Leave out the headline and the footnote and crop the space they
        took, for a document that carries them in its own caption.
    """
    if bare:
        for artist in fig.findobj(
            lambda a: a.get_gid() in (HEADLINE_ID, FOOTNOTE_ID)
        ):
            artist.set_visible(False)
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    else:
        fig.savefig(path, dpi=DPI)
    plt.close(fig)


def save_figures(
    results: StudyResults, folder: Path, prefix: str, bare: bool = False
) -> list[Path]:
    """Draw every figure and save it as a PNG file.

    Parameters
    ----------
    results : StudyResults
        Result tables of the run.
    folder : pathlib.Path
        Output folder, created if missing.
    prefix : str
        Prefix of the file names, such as the run's prefix.
    bare : bool, default False
        Leave out headlines and footnotes (see :func:`save_figure`).

    Returns
    -------
    list of pathlib.Path
        The files written, in the order of ``FIGURES``.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES.items():
        path = folder / f"{prefix}_{name}.png"
        save_figure(draw(results), path, bare)
        paths.append(path)
    return paths


def spread_labels(positions: Sequence[float], min_gap: float) -> list[float]:
    """Move label positions apart so that neighbours are far enough.

    Labels are taken from the lowest up; each is raised just enough to
    sit ``min_gap`` above the one below it.

    Parameters
    ----------
    positions : sequence of float
        Wanted position of each label.
    min_gap : float
        Smallest distance between two labels.

    Returns
    -------
    list of float
        Position of each label, in the input order.
    """
    placed: list[float] = [0.0] * len(positions)
    floor = -np.inf
    for index in np.argsort(positions, kind="stable"):
        placed[index] = max(float(positions[index]), floor)
        floor = placed[index] + min_gap
    return placed


@contextmanager
def figure_style() -> Iterator[None]:
    """Apply the shared style while a figure is drawn.

    Yields
    ------
    None
        The style applies inside the ``with`` block.
    """
    with plt.rc_context(STYLE):
        yield


def clean_axes(ax: Axes, grid_axis: Literal["x", "y"]) -> None:
    """Give a panel the shared look: grey, white grid, no frame.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel to style.
    grid_axis : {"x", "y"}
        Axis whose grid lines are drawn.
    """
    ax.set_facecolor(PANEL)
    ax.grid(axis=grid_axis, color="white", lw=1.2)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def _legend(fig: Figure, ax: Axes, columns: int) -> None:
    """Place the legend of one panel at the top left of the figure."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.94),
        ncol=columns,
        frameon=False,
    )


def _signed(value: float, digits: int) -> str:
    """Return ``value`` with its sign, using a true minus sign.

    Parameters
    ----------
    value : float
        Number to format.
    digits : int
        Digits after the decimal point.

    Returns
    -------
    str
        Such as ``"+43.5"`` or ``"\N{MINUS SIGN}28.5"``.
    """
    return f"{value:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def finish_figure(
    fig: Figure,
    headline: str,
    note: str,
    top: float,
    left: float = 0.0,
    bottom: float = 0.08,
) -> None:
    """Add the headline and footnote and fit the panels between them.

    The headline, the figure's legends and the footnote are measured
    once drawn, so that the panels never run into them whatever the
    text size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to finish.
    headline : str
        Headline stating the finding, at the top left.
    note : str
        Footnote saying what is shown, wrapped to the figure's width.
    top, left, bottom : float
        Edges of the area the panels are fitted into, as shares of the
        figure; ``top`` is lowered and ``bottom`` raised as far as the
        headline, legends and footnote need.
    """
    # Times-style fonts have tall lines; tighten multi-line labels.
    for text in fig.findobj(Text):
        text.set_linespacing(LINE_SPACING)
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    gap = GAP_POINTS / (fig.get_figheight() * 72)

    def extent(artist: Any) -> Any:
        return artist.get_window_extent(renderer).transformed(
            fig.transFigure.inverted()
        )

    title = fig.suptitle(
        # The headline is set 1.5 times larger than the footnote.
        "\n".join(textwrap.wrap(headline, round(FOOTNOTE_CHARS / 1.5))),
        x=0.01,
        y=0.99,
        ha="left",
        va="top",
        fontsize=12 * TEXT_SCALE,
        gid=HEADLINE_ID,
    )
    upper = extent(title).y0 - gap
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.01, upper), transform=fig.transFigure)
        upper = extent(legend).y0 - gap
    footnote = fig.text(
        0.01,
        0.01,
        "\n".join(textwrap.wrap(note, FOOTNOTE_CHARS)),
        color=TEXT_MUTED,
        fontsize=8 * TEXT_SCALE,
        gid=FOOTNOTE_ID,
    )
    lower = max(bottom, extent(footnote).y1 + gap)
    upper = min(top, upper)
    fig.tight_layout(rect=(left, lower, 1, upper), w_pad=3.5)
    # tight_layout also makes room for the headline, which is already
    # outside the rectangle; stretch the panels to its edges instead.
    panels = [ax.get_tightbbox(renderer) for ax in fig.axes]
    reach = Bbox.union([box for box in panels if box is not None])
    reach = reach.transformed(fig.transFigure.inverted())
    params = fig.subplotpars
    stretched_top = params.top + upper - reach.y1
    stretched_bottom = params.bottom + lower - reach.y0
    # Labels drawn far outside a panel can make the stretch meaningless;
    # keep tight_layout's result then.
    if stretched_top - stretched_bottom > MIN_PANEL_HEIGHT:
        fig.subplots_adjust(top=stretched_top, bottom=stretched_bottom)


def _estimator_axis(ax: Axes) -> None:
    """Label the y-axis with the estimators, the first at the top."""
    ax.set_yticks(np.arange(len(ESTIMATORS)), list(ESTIMATOR_LABELS.values()))
    ax.set_ylim(len(ESTIMATORS) - 0.5, -0.5)


def _true_effect(
    summary: pd.DataFrame,
    outcome: str,
    scenario: str,
    horizon: str = "short_run",
) -> float:
    """Return the fleet's mean true effect in one scenario."""
    rows = _scenario_rows(summary, outcome, scenario, horizon)
    return rows["mean_true_effect"].astype(float)[EXACT]


def _scenario_rows(
    summary: pd.DataFrame,
    outcome: str,
    scenario: str,
    horizon: str = "short_run",
) -> pd.DataFrame:
    """Return one scenario's summary rows by estimator, in order."""
    rows = summary[
        (summary["outcome"] == outcome)
        & (summary["scenario"] == scenario)
        & (summary["horizon"] == horizon)
    ]
    return rows.set_index("estimator").loc[list(ESTIMATORS)]


def _fleet_line(
    rows: pd.DataFrame, sign: float, quantity: str, target: str
) -> pd.Series:
    """Return one fleet-scaling quantity by fleet size, signed."""
    chosen = rows[(rows["quantity"] == quantity) & (rows["target"] == target)]
    values = chosen.set_index("fleet_factor")["mean_true_effect"]
    return sign * values.astype(float)


def _by_scenario(
    summary: pd.DataFrame, outcome: str, column: str
) -> pd.DataFrame:
    """Return a short-run measure by estimator (rows) and scenario."""
    rows = summary[
        (summary["outcome"] == outcome) & (summary["horizon"] == "short_run")
    ]
    table = rows.pivot(index="estimator", columns="scenario", values=column)
    return table.loc[list(ESTIMATORS), list(SCENARIOS)]


def _range_panel(
    ax: Axes,
    table: pd.DataFrame,
    limits: tuple[float, float],
    band: tuple[float, float],
    label: str,
    reference: float,
) -> None:
    """Draw each estimator's range across scenarios, S6 highlighted."""
    low, high = limits
    width = high - low
    ax.axvspan(*band, color=GOOD_BAND, zorder=0)
    ax.axvline(reference, color=TEXT_MUTED, lw=1)
    for row, estimator in enumerate(ESTIMATORS):
        values = table.loc[estimator].to_numpy(dtype=float)
        shown = np.clip(values, low, high)
        ax.plot(
            [shown.min(), shown.max()],
            [row, row],
            color=LIGHT,
            lw=6,
            solid_capstyle="round",
            zorder=1,
        )
        others = shown[:-1]
        ax.scatter(
            others,
            np.full(len(others), row),
            s=16,
            color=TEXT_MUTED,
            zorder=2,
            label="Other scenarios" if row == 0 else None,
        )
        ax.scatter(
            shown[-1],
            row,
            s=70,
            color=HIGHLIGHT,
            edgecolor="white",
            lw=1.5,
            zorder=3,
            label=DEEP_DIVE_LABEL if row == 0 else None,
        )
        for edge, beyond in ((low, values < low), (high, values > high)):
            if beyond.any():
                inward = 0.06 * width if edge == low else -0.06 * width
                ax.annotate(
                    "",
                    xy=(edge, row),
                    xytext=(edge + inward, row),
                    arrowprops={"arrowstyle": "-|>", "color": TEXT_MUTED},
                )
    ax.set_xlim(low - 0.03 * width, high + 0.03 * width)
    _estimator_axis(ax)
    ax.set_xlabel(label)
    clean_axes(ax, "x")


def _cut_bars(
    ax: Axes,
    lengths: np.ndarray,
    offset: float,
    colour: str,
    label: str,
) -> None:
    """Draw one bar per estimator, broken where beyond the cut."""
    for row, length in enumerate(lengths):
        name = label if row == 0 else None
        if length <= RELATIVE_CUT:
            ax.barh(row + offset, length, 0.36, color=colour, label=name)
        else:
            # A gap before the bar's end marks that it continues.
            ax.barh(
                row + offset, RELATIVE_CUT - 12, 0.36, color=colour, label=name
            )
            ax.barh(row + offset, 8, 0.36, left=RELATIVE_CUT - 8, color=colour)
        ax.text(
            min(length, RELATIVE_CUT) + 2,
            row + offset,
            f"{length:.0f}",
            va="center",
            fontsize=7.5 * TEXT_SCALE,
            color=TEXT_MUTED,
        )


def _error_spread_panel(
    ax: Axes, replications: pd.DataFrame, outcome: str
) -> float:
    """Draw errors against the short-run truth; return that truth."""
    rows = replications[replications["outcome"] == outcome]
    by_run = {
        horizon: rows[rows["horizon"] == horizon].set_index(
            ["replication", "estimator"]
        )
        for horizon in ("short_run", "long_run")
    }
    short, long = by_run["short_run"], by_run["long_run"]
    truth = float(short["true_effect"].xs(EXACT, level="estimator").mean())
    gap = float((long["true_effect"] - short["true_effect"]).mean())
    errors = short["estimate"] - short["true_effect"]
    spreads = {}
    for estimator in ESTIMATORS:
        error = errors.xs(estimator, level="estimator")
        low, high = error.quantile([0.05, 0.95])
        spreads[estimator] = (float(error.mean()), float(low), float(high))
    reach = 1.25 * max(
        abs(gap),
        *(
            max(abs(value) for value in spread)
            for estimator, spread in spreads.items()
            if estimator != NOISY
        ),
    )
    ax.axvline(0, color=HIGHLIGHT, lw=2, label="Short-run truth")
    ax.axvline(gap, color=LONG_RUN, lw=2, ls="--", label="Long-run truth")
    for row, (estimator, (mean, low, high)) in enumerate(spreads.items()):
        noisy = estimator == NOISY
        ax.plot(
            [max(low, -reach), min(high, reach)],
            [row, row],
            color=TEXT_MUTED if noisy else LIGHT,
            lw=2 if noisy else 5,
            ls=(0, (2, 2)) if noisy else "-",
            solid_capstyle="round",
            label="E5: 5th to 95th percentile" if noisy else None,
        )
        ax.scatter(
            np.clip(mean, -reach, reach),
            row,
            s=55,
            color=TEXT,
            edgecolor="white",
            lw=1.5,
            zorder=3,
        )
        if noisy:
            ax.text(
                0.97 * reach,
                row + 0.36,
                f"5–95%: {_signed(low, 0)} to {_signed(high, 0)}",
                ha="right",
                va="center",
                fontsize=7.5 * TEXT_SCALE,
                color=TEXT_MUTED,
            )
        for side, beyond in ((-1, low < -reach), (1, high > reach)):
            if beyond:
                ax.annotate(
                    "",
                    xy=(side * reach, row),
                    xytext=(side * reach * 0.82, row),
                    arrowprops={"arrowstyle": "-|>", "color": TEXT_MUTED},
                )
    ax.set_xlim(-reach, reach)
    ax.set_yticks(np.arange(len(ESTIMATORS)), list(ESTIMATOR_LABELS.values()))
    ax.set_ylim(len(ESTIMATORS) - 0.4, -0.6)
    ax.set_xlabel("Estimate minus short-run truth")
    clean_axes(ax, "x")
    return truth


def _marginal_panel(
    ax: Axes, lines: Sequence[tuple[pd.Series, str, float, str]]
) -> None:
    """Draw effect-per-MW lines against fleet size, labelled at the end."""
    sizes = lines[0][0].index.to_numpy(dtype=float)
    top = max(float(values.max()) for values, *_ in lines)
    ax.axvline(1.0, color="white", lw=10, zorder=0)
    ax.text(
        1.0,
        0.0,
        "today's\nfleet",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8 * TEXT_SCALE,
        color=TEXT_MUTED,
    )
    label_at = spread_labels(
        [float(values.iloc[-1]) for values, *_ in lines], 0.2 * top
    )
    for (values, colour, width, label), position in zip(
        lines, label_at, strict=True
    ):
        ax.plot(
            sizes,
            values.to_numpy(dtype=float),
            color=colour,
            lw=width,
            marker="o",
            ms=4,
        )
        ax.text(
            sizes[-1] + 0.07,
            position,
            label,
            color=colour,
            va="center",
            fontsize=8.5 * TEXT_SCALE,
        )
    ax.set_xlim(sizes[0] - 0.1, sizes[-1] + 0.45)
    ax.set_ylim(0, None)
    ax.set_xticks(sizes, [f"{size:g}×" for size in sizes])
    clean_axes(ax, "y")
    ax.tick_params(axis="y", colors=TEXT_MUTED)


def _group_panel(
    ax: Axes, fleet: float, segments: Sequence[Sequence[float]]
) -> None:
    """Draw the fleet effect and the stacked sums of group effects."""
    ax.barh(0, fleet, 0.55, color=TEXT_MUTED)
    ax.text(
        fleet,
        0,
        f"  {fleet:.1f}",
        va="center",
        fontsize=8.5 * TEXT_SCALE,
    )
    for row, values in enumerate(segments, start=1):
        left = 0.0
        for value, shade in zip(values, GROUP_SHADES, strict=True):
            ax.barh(
                row,
                value,
                0.55,
                left=left,
                color=shade,
                edgecolor="white",
                lw=1.5,
            )
            if value > 0.06 * fleet:
                ax.text(
                    left + value / 2,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8 * TEXT_SCALE,
                    color="white" if shade == GROUP_SHADES[-1] else TEXT,
                )
            left += value
        box = {"fc": PANEL, "ec": "none", "pad": 1}
        ax.text(
            left + 0.012 * fleet,
            row - 0.04,
            f"{left:.1f}",
            va="bottom",
            fontsize=8.5 * TEXT_SCALE,
            zorder=4,
            bbox=box,
        )
        ax.text(
            left + 0.012 * fleet,
            row + 0.02,
            f"{1 - left / fleet:.0%} below fleet effect",
            va="top",
            fontsize=8 * TEXT_SCALE,
            color=TEXT_MUTED,
            zorder=4,
            bbox=box,
        )
    ax.plot(
        [fleet, fleet],
        [-0.3, len(segments) + 0.35],
        color=TEXT_MUTED,
        lw=0.9,
        ls=(0, (3, 2)),
        zorder=3,
    )
    ax.set_yticks(np.arange(len(segments) + 1), [""] * (len(segments) + 1))
    ax.set_ylim(len(segments) + 0.6, -0.6)
    ax.set_xlim(0, 1.45 * fleet)
    clean_axes(ax, "x")


def _group_row_labels(ax: Axes) -> None:
    """Write each bar's name and description left of the first panel."""
    axis = ax.get_yaxis_transform()
    for row, (name, description) in enumerate(GROUP_ROWS):
        ax.text(
            -0.03,
            row - 0.12,
            name,
            transform=axis,
            ha="right",
            va="bottom",
            fontsize=9 * TEXT_SCALE,
        )
        ax.text(
            -0.03,
            row - 0.1,
            description,
            transform=axis,
            ha="right",
            va="top",
            fontsize=8.5 * TEXT_SCALE,
            color=TEXT_MUTED,
        )
