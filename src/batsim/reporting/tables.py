"""Tables of the Supplementary Material.

Builds the content of every supplementary table from the result files the
study's scripts write, with every number formatted as it is reported,
and writes each table as a CSV file:

- Tables S1 to S7, one per outcome: the performance of every
  estimator in every scenario against the true short-run effect.
- Tables S8.1 to S8.7: group effects in S0 and S6.
- Tables S9.1 to S9.7: fleet scaling in S0 and S6.

The performance measures are those of ``batsim.evaluation.metrics``.
Each CSV file has one row above each scenario's rows, naming the
scenario. Section introductions, table titles and notes go into one
text file next to the tables.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from batsim.evaluation.files import REPLICATIONS_SUFFIX
from batsim.evaluation.group_and_marginal import FLEET_STEP
from batsim.reporting.labels import (
    DEEP_DIVE,
    ESTIMATORS,
    EXACT,
    EXTENSION_SCENARIOS,
    LEARNED_STACK,
    OUTCOMES,
    SCENARIOS,
    Outcome,
    battery_mw,
    estimator_label,
    group_label,
    scenario_label,
)

MINUS = "−"
"""Minus sign used in place of the hyphen."""
DASH = "–"
"""Shown where a measure is not available."""
RELATIVE_LIMIT = 999.0
"""Relative values beyond this percentage are shown truncated."""

MAIN_COLUMNS = (
    "Estimator",
    "Bias (MCSE)",
    "Rel. bias",
    "RMSE",
    "Coverage (%)",
    "Mean CI width",
)
GROUP_COLUMNS = (
    "Group",
    "True direct",
    "True total",
    "Bias (MCSE)",
    "Rel. bias",
    "Bias (MCSE)",
    "Rel. bias",
    "Cov. (%)",
    "Bias (MCSE)",
    "Rel. bias",
    "Cov. (%)",
)
GROUP_HEADINGS = (
    ("", 1),
    ("True effects", 2),
    ("E4 against the total effect", 2),
    ("E3a against the direct effect", 3),
    ("E3a against the total effect", 3),
)
SCALING_COLUMNS = (
    "Fleet size",
    "True value",
    "Value",
    "Minus true (MCSE)",
    "Rel.",
    "Value",
    "Minus true (MCSE)",
    "Rel.",
    "Bias (MCSE)",
    "Rel. bias",
    "Cov. (%)",
    "Bias (MCSE)",
    "Rel. bias",
    "Cov. (%)",
)
SCALING_HEADINGS = (
    ("", 2),
    ("Proxy A: fleet average (E4)", 3),
    ("Proxy B: schedule scaled up (E4)", 3),
    ("E3a estimating proxy A", 3),
    ("E3a estimating proxy B", 3),
)

NEAR_ZERO_NOTES = {
    "wind_capture_price": (
        "The true effects on the wind capture price are close to zero, so "
        "relative values are not meaningful for this outcome; values "
        f"beyond ±{RELATIVE_LIMIT:.0f}% are truncated."
    ),
    "negative_price_share": (
        "Values are in percentage points. The true effects are about one "
        "percentage point, so relative values are not meaningful for this "
        f"outcome; values beyond ±{RELATIVE_LIMIT:.0f}% are truncated."
    ),
}
"""Extra notes for outcomes whose true effect is close to zero."""


@dataclasses.dataclass(frozen=True)
class Block:
    """Rows of one scenario in a table.

    Attributes
    ----------
    header : str
        Text of the row above the block.
    rows : tuple of tuple of str
        One tuple of cell texts per row.
    total_last : bool
        Whether the last row is a total, set apart in bold.
    """

    header: str
    rows: tuple[tuple[str, ...], ...]
    total_last: bool = False


@dataclasses.dataclass(frozen=True)
class Table:
    """One supplementary table.

    Attributes
    ----------
    name : str
        Name of the table's file, such as ``"S1_solar_capture_price"``.
    title : str
        Title, with the table's number.
    columns : tuple of str
        Column headings.
    blocks : tuple of Block
        Rows, one block per scenario.
    note : str
        Note below the table.
    headings : tuple of tuple of str and int
        Optional headings above groups of columns, each with the number
        of columns it spans.
    """

    name: str
    title: str
    columns: tuple[str, ...]
    blocks: tuple[Block, ...]
    note: str
    headings: tuple[tuple[str, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class Section:
    """Tables under one heading.

    Attributes
    ----------
    heading : str
        Heading of the section.
    intro : str
        Paragraph below the heading.
    tables : tuple of Table
        The section's tables.
    """

    heading: str
    intro: str
    tables: tuple[Table, ...]


@dataclasses.dataclass(frozen=True)
class SupplementResults:
    """Result files the Supplementary Material is built from.

    Attributes
    ----------
    run : str
        Prefix shared by the run's files.
    summary : pandas.DataFrame
        Performance summary of the main study, all scenarios, with a
        ``scenario`` column.
    group_summary : pandas.DataFrame
        Group-effect summaries of ``EXTENSION_SCENARIOS``, with a
        ``scenario`` column.
    group_replications : pandas.DataFrame
        Every replication of the group-effect study, likewise.
    scaling_summary : pandas.DataFrame
        Fleet-scaling summaries, likewise.
    battery_mw : dict of str to float
        Power of each battery group in MW, in the calibrated order.
    """

    run: str
    summary: pd.DataFrame
    group_summary: pd.DataFrame
    group_replications: pd.DataFrame
    scaling_summary: pd.DataFrame
    battery_mw: dict[str, float]


def load_supplement_results(folder: Path, run: str) -> SupplementResults:
    """Read the result files of one configuration.

    Parameters
    ----------
    folder : pathlib.Path
        Folder with the result files.
    run : str
        Prefix shared by the result files: the name of the
        configuration, such as ``"base"``.

    Returns
    -------
    SupplementResults
        The tables the Supplementary Material needs.
    """

    def read(scenarios: tuple[str, ...], suffix: str) -> pd.DataFrame:
        return pd.concat(
            [
                pd.read_csv(folder / f"{run}_{scenario}_{suffix}").assign(
                    scenario=scenario
                )
                for scenario in scenarios
            ],
            ignore_index=True,
        )

    return SupplementResults(
        run=run,
        summary=read(tuple(SCENARIOS), "summary.csv"),
        group_summary=read(EXTENSION_SCENARIOS, "group_effects_summary.csv"),
        group_replications=read(
            EXTENSION_SCENARIOS, f"group_effects{REPLICATIONS_SUFFIX}"
        ),
        scaling_summary=read(EXTENSION_SCENARIOS, "fleet_scaling_summary.csv"),
        battery_mw=battery_mw(
            json.loads(
                (
                    folder / f"{run}_{DEEP_DIVE}"
                    "_group_and_marginal_metadata.json"
                ).read_text(encoding="utf-8")
            )
        ),
    )


def supplement_sections(results: SupplementResults) -> list[Section]:
    """Return every section of the Supplementary Material.

    Parameters
    ----------
    results : SupplementResults
        Result tables of the run.

    Returns
    -------
    list of Section
        The main study's tables, then the extensions' tables.
    """
    return [main_section(results), extension_section(results)]


def main_section(results: SupplementResults) -> Section:
    """Return Tables S1 to S7: performance by outcome and scenario.

    Parameters
    ----------
    results : SupplementResults
        Result tables of the run.

    Returns
    -------
    Section
        One table per outcome, one block per scenario.
    """
    n = _replications(results.summary)
    tables = []
    for k, (outcome, spec) in enumerate(OUTCOMES.items(), start=1):
        rows = results.summary[
            (results.summary["outcome"] == outcome)
            & (results.summary["horizon"] == "short_run")
        ]
        blocks = []
        for scenario in SCENARIOS:
            chosen = rows[rows["scenario"] == scenario]
            exact = _pick(chosen, estimator=EXACT)
            truth = spec.scale * float(exact["mean_true_effect"])
            blocks.append(
                Block(
                    f"{scenario_label(scenario)}  (true effect "
                    f"{signed(truth)} {spec.unit})",
                    tuple(
                        _main_row(
                            _pick(chosen, estimator=estimator),
                            estimator,
                            spec,
                        )
                        for estimator in _estimators(chosen)
                    ),
                )
            )
        tables.append(
            Table(
                f"S{k}_{outcome}",
                f"Table S{k}. {spec.title} ({spec.unit})",
                MAIN_COLUMNS,
                tuple(blocks),
                _note(
                    "Effects against the true short-run effect; "
                    f"{n} replications per scenario.",
                    outcome,
                ),
            )
        )
    return Section(
        "Monte Carlo results by outcome and scenario",
        "Each table reports, for one outcome, the performance of every "
        "estimator in every scenario against the true short-run effect "
        f"of the battery fleet, over {n} replications per scenario. Bias "
        "is the mean of estimate minus true effect, with its Monte Carlo "
        "standard error (MCSE) in brackets; relative bias divides it by "
        "the mean true effect. RMSE is the root mean squared error. "
        "Coverage is the share of replications whose 95% interval "
        "contains the true effect (Monte Carlo standard error about 2 "
        "points near 95%). E4 has zero standard error, so its coverage of "
        "100% is trivial and its interval width is zero.",
        tuple(tables),
    )


def extension_section(results: SupplementResults) -> Section:
    """Return Tables S8 and S9: group effects and fleet scaling.

    Parameters
    ----------
    results : SupplementResults
        Result tables of the run.

    Returns
    -------
    Section
        For each outcome a group-effect table, then for each outcome a
        fleet-scaling table.
    """
    n = _replications(results.group_summary)
    groups = [
        group_table(results, outcome, f"S8.{k}")
        for k, outcome in enumerate(OUTCOMES, start=1)
    ]
    scaling = [
        scaling_table(results, outcome, f"S9.{k}")
        for k, outcome in enumerate(OUTCOMES, start=1)
    ]
    names = " and ".join(EXTENSION_SCENARIOS)
    return Section(
        "Group effects and fleet scaling",
        "Tables S8 and S9 report the group effects and fleet scaling for "
        f"{names}, with {n} replications each and the same performance "
        "measures as "
        "Tables S1 to S7. Table S8 removes one battery group by storage "
        "duration at a time. The direct effect keeps the other groups' "
        "plans and all offers fixed; E4 recovers it exactly, so its bias "
        "against the direct effect (zero) is not shown. The total effect "
        "simulates the market again without the group, so the other "
        "batteries re-plan and, in S6, thermal offers respond. The sum "
        "row adds the three groups replication by replication; intervals "
        "for sums are not computed, so coverage is not reported there. "
        "Table S9 compares two quantities that E4 measures exactly from "
        "data with the true marginal value, which is the change when the "
        f"fleet grows by one step of {FLEET_STEP:g}× today's fleet (about "
        f"{FLEET_STEP * sum(results.battery_mw.values()):,.0f} MW) and "
        "the market is simulated again. Proxy A is the effect of removing "
        "the whole fleet, with thermal offers fixed, divided by the fleet "
        "size. "
        "Proxy B scales every battery's observed hourly schedule up by "
        "one step, with nothing re-planning and offers fixed. All values "
        "in Table S9 are per 100 MW of storage power, and each row is "
        "the step starting from that fleet size.",
        (*groups, *scaling),
    )


def group_table(
    results: SupplementResults, outcome: str, number: str
) -> Table:
    """Return the group-effect table of one outcome.

    Parameters
    ----------
    results : SupplementResults
        Result tables of the run.
    outcome : str
        Outcome of the table.
    number : str
        Table number, such as ``"S8.1"``.

    Returns
    -------
    Table
        One block per scenario: a row per battery group and a row with
        their sum.
    """
    spec = OUTCOMES[outcome]
    summary = results.group_summary[
        results.group_summary["outcome"] == outcome
    ]
    blocks = []
    for scenario in EXTENSION_SCENARIOS:
        rows = summary[summary["scenario"] == scenario]
        lines = []
        for battery, mw in results.battery_mw.items():
            mine = rows[rows["battery"] == battery]
            direct = _pick(mine, estimator=EXACT, target="direct")
            total = _pick(mine, estimator=EXACT, target="total")
            lines.append(
                (
                    f"{group_label(battery)} ({mw:,.0f} MW)",
                    signed(spec.scale * direct["mean_true_effect"]),
                    signed(spec.scale * total["mean_true_effect"]),
                    *_bias_cells(total, spec.scale, coverage=False),
                    *_bias_cells(
                        _pick(mine, estimator=LEARNED_STACK, target="direct"),
                        spec.scale,
                    ),
                    *_bias_cells(
                        _pick(mine, estimator=LEARNED_STACK, target="total"),
                        spec.scale,
                    ),
                )
            )
        lines.append(_group_sum_row(results, scenario, outcome, spec))
        blocks.append(
            Block(
                f"{scenario_label(scenario)}  "
                f"({_fleet_effects(results, scenario, outcome, spec)})",
                tuple(lines),
                total_last=True,
            )
        )
    return Table(
        f"{number}_group_effects_{outcome}",
        f"Table {number}. Group effects on {_subject(spec.title)} "
        f"({spec.unit})",
        GROUP_COLUMNS,
        tuple(blocks),
        _note(
            f"{_replications(summary)} replications per scenario. E4 "
            "against the total effect equals the direct effect minus the "
            "total effect.",
            outcome,
        ),
        GROUP_HEADINGS,
    )


def scaling_table(
    results: SupplementResults, outcome: str, number: str
) -> Table:
    """Return the fleet-scaling table of one outcome.

    Parameters
    ----------
    results : SupplementResults
        Result tables of the run.
    outcome : str
        Outcome of the table.
    number : str
        Table number, such as ``"S9.1"``.

    Returns
    -------
    Table
        One block per scenario, one row per fleet size.
    """
    spec = OUTCOMES[outcome]
    summary = results.scaling_summary[
        results.scaling_summary["outcome"] == outcome
    ]
    blocks = []
    for scenario in EXTENSION_SCENARIOS:
        rows = summary[summary["scenario"] == scenario]
        lines = []
        for factor in sorted(rows["fleet_factor"].unique()):
            at = rows[rows["fleet_factor"] == factor]
            proxy_a = _pick(
                at, estimator=EXACT, quantity="average", target="marginal"
            )
            proxy_b = _pick(
                at,
                estimator=EXACT,
                quantity="direct_marginal",
                target="marginal",
            )
            stack_a = _pick(
                at,
                estimator=LEARNED_STACK,
                quantity="average",
                target="average",
            )
            stack_b = _pick(
                at,
                estimator=LEARNED_STACK,
                quantity="direct_marginal",
                target="direct_marginal",
            )
            today = "  (today)" if factor == 1 else ""
            lines.append(
                (
                    f"{factor:g}×{today}",
                    signed(spec.scale * proxy_a["mean_true_effect"]),
                    signed(spec.scale * proxy_a["mean_estimate"]),
                    *_bias_cells(proxy_a, spec.scale, coverage=False),
                    signed(spec.scale * proxy_b["mean_estimate"]),
                    *_bias_cells(proxy_b, spec.scale, coverage=False),
                    *_bias_cells(stack_a, spec.scale),
                    *_bias_cells(stack_b, spec.scale),
                )
            )
        blocks.append(Block(scenario_label(scenario), tuple(lines)))
    unit = f"{spec.unit} per 100 MW of storage"
    return Table(
        f"{number}_fleet_scaling_{outcome}",
        f"Table {number}. Fleet scaling of the effect on "
        f"{_subject(spec.title)} ({unit})",
        SCALING_COLUMNS,
        tuple(blocks),
        _note(
            f"{_replications(summary)} replications per scenario. "
            '"Minus true" is the proxy minus the true marginal value; '
            '"Rel." divides it by the true marginal value. E3a columns '
            "report bias against the proxy E3a estimates, not against the "
            "true marginal value.",
            outcome,
        ),
        SCALING_HEADINGS,
    )


def write_tables(
    sections: list[Section], folder: Path, prefix: str
) -> list[Path]:
    """Write every table as a CSV file, and the text around them.

    Parameters
    ----------
    sections : list of Section
        Sections of the Supplementary Material.
    folder : pathlib.Path
        Output folder, created if missing.
    prefix : str
        Prefix of the file names, such as the run's prefix.

    Returns
    -------
    list of pathlib.Path
        One CSV file per table, in order, then the text file with the
        section introductions, titles and notes.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    text = []
    for section in sections:
        text += [section.heading, "", section.intro, ""]
        for table in section.tables:
            path = folder / f"{prefix}_table_{table.name}.csv"
            # With a byte order mark, Excel reads the minus signs right.
            table_frame(table).to_csv(path, index=False, encoding="utf-8-sig")
            paths.append(path)
            text += [table.title, table.note, ""]
    notes = folder / f"{prefix}_tables_text.txt"
    notes.write_text("\n".join(text), encoding="utf-8")
    return [*paths, notes]


def table_frame(table: Table) -> pd.DataFrame:
    """Return a table as a data frame of text.

    Each block is preceded by a row with its header in the first
    column. Column headings carry the heading of their group of
    columns, if any, such as ``"E3a against the total effect: Rel.
    bias"``.

    Parameters
    ----------
    table : Table
        Table to convert.

    Returns
    -------
    pandas.DataFrame
        One column per table column, all text.
    """
    groups = [
        label
        for label, span in table.headings or (("", len(table.columns)),)
        for _ in range(span)
    ]
    columns = [
        f"{group}: {column}" if group else column
        for group, column in zip(groups, table.columns, strict=True)
    ]
    rows: list[tuple[str, ...]] = []
    for block in table.blocks:
        rows.append((block.header, *[""] * (len(columns) - 1)))
        rows.extend(block.rows)
    return pd.DataFrame(rows, columns=columns)


LATEX_CHARACTERS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "−": "$-$",
    "–": "--",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "×": r"$\times$",
    ">": r"$>$",
    "<": r"$<$",
}
"""Characters that LaTeX needs written differently."""


def latex_text(text: str) -> str:
    """Escape text for LaTeX.

    Parameters
    ----------
    text : str
        Plain text, possibly with the characters in
        ``LATEX_CHARACTERS``.

    Returns
    -------
    str
        The text with those characters replaced.
    """
    return "".join(LATEX_CHARACTERS.get(char, char) for char in text)


TABLE_REFERENCE = re.compile(
    r"Tables? S\d+(?:\.\d+)?(?:(?:, | and | to )S\d+(?:\.\d+)?)*"
)
"""A mention of one or more supplementary tables, such as
"Table S10" or "Tables S1 to S7"."""


def table_label(number: str) -> str:
    """Return the LaTeX label of a supplementary table.

    A table family such as ``"Table S8"`` points to its first table,
    S8.1.

    Parameters
    ----------
    number : str
        The table's number, with or without the word "Table", such as
        ``"Table S8.1"``, ``"S10"`` or ``"S8"``.

    Returns
    -------
    str
        The label, such as ``"tbl-S8.1"``.
    """
    code = number.split()[-1]
    if code in ("S8", "S9"):
        code += ".1"
    return f"tbl-{code}"


def latex_paragraph(text: str) -> str:
    r"""Escape a paragraph for LaTeX and link its table mentions.

    Only the table numbers are linked, as in "Table S10" or "Tables S1
    to S7", which is how Quarto's cross-references appear in the paper.

    Parameters
    ----------
    text : str
        Plain text that may mention supplementary tables.

    Returns
    -------
    str
        LaTeX code with a ``\hyperref`` for every table mentioned.
    """

    def link(match: re.Match[str]) -> str:
        return re.sub(
            r"S\d+(?:\.\d+)?",
            lambda code: (
                rf"\hyperref[{table_label(code.group(0))}]"
                rf"{{{code.group(0)}}}"
            ),
            match.group(0),
        )

    return TABLE_REFERENCE.sub(link, latex_text(text))


def latex_table(table: Table, caption: str | None = None) -> str:
    """Typeset a table as a LaTeX ``longtable``.

    The table keeps its own number in an unnumbered caption, so that
    sub-tables such as S8.1 are numbered as in the CSV files; on later
    pages the caption is shortened to the number. Groups
    of columns get a spanning heading, each block a row with its
    header in italics, and a total row is set in bold. The note follows
    the table.

    Parameters
    ----------
    table : Table
        Table to typeset.
    caption : str, optional
        Caption to use instead of the table's title, such as the title
        followed by the table's main takeaway.

    Returns
    -------
    str
        LaTeX code; needs the ``longtable``, ``booktabs``, ``caption``
        and ``hyperref`` packages. The table is labelled with
        ``table_label``, so that text can link to it.
    """
    n = len(table.columns)
    head = [r"\toprule"]
    if table.headings:
        cells, rules, start = [], [], 1
        for label, span in table.headings:
            cells.append(
                rf"\multicolumn{{{span}}}{{c}}{{{latex_text(label)}}}"
                if label
                else " & " * (span - 1)
            )
            if label:
                rules.append(rf"\cmidrule(lr){{{start}-{start + span - 1}}}")
            start += span
        head += [" & ".join(cells) + r" \\", " ".join(rules)]
    head += [
        " & ".join(latex_text(column) for column in table.columns) + r" \\",
        r"\midrule",
    ]
    number = table.title.split(". ")[0]
    lines = [
        r"\phantomsection\label{" + table_label(number) + "}",
        r"\begin{longtable}{l" + "r" * (n - 1) + "}",
        r"\caption*{" + latex_text(caption or table.title) + r"}\\",
        *head,
        r"\endfirsthead",
        r"\caption*{" + latex_text(number) + r" (continued)}\\",
        *head,
        r"\endhead",
    ]
    for block in table.blocks:
        lines.append(
            rf"\multicolumn{{{n}}}{{l}}{{\textit{{{latex_text(block.header)}}}}}"
            r" \\"
        )
        for k, row in enumerate(block.rows, start=1):
            cells = [latex_text(cell) for cell in row]
            if block.total_last and k == len(block.rows):
                cells = [
                    rf"\textbf{{{cell}}}" if cell else "" for cell in cells
                ]
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{longtable}",
        r"\vspace{-0.8em}{\footnotesize " + latex_text(table.note) + "}",
        "",
    ]
    return "\n".join(lines)


def _subject(title: str) -> str:
    """Turn an outcome's title into the subject of a phrase.

    ``"Solar capture price"`` becomes ``"the solar capture price"`` and
    ``"Curtailment"`` becomes ``"curtailment"``.
    """
    lower = title[0].lower() + title[1:]
    return lower if lower == "curtailment" else f"the {lower}"


def signed(value: float) -> str:
    """Format a value with two decimals and its sign.

    Values that round to zero are shown without a sign.

    Parameters
    ----------
    value : float
        Value to format.

    Returns
    -------
    str
        Such as ``"+1.25"``, ``"−0.30"`` or ``"0.00"``.
    """
    if round(value, 2) == 0:
        return "0.00"
    return f"{value:+.2f}".replace("-", MINUS)


def relative(share: float) -> str:
    """Format a relative value as a signed whole percentage.

    Parameters
    ----------
    share : float
        Value as a share, such as 0.13 for 13%.

    Returns
    -------
    str
        Such as ``"+13%"``, ``"0%"``, ``"> +999%"``, or a dash when not
        a number.
    """
    if not np.isfinite(share):
        return DASH
    percent = 100 * share
    if percent > RELATIVE_LIMIT:
        return f"> +{RELATIVE_LIMIT:.0f}%"
    if percent < -RELATIVE_LIMIT:
        return f"< {MINUS}{RELATIVE_LIMIT:.0f}%"
    if round(percent) == 0:
        return "0%"
    return f"{percent:+.0f}%".replace("-", MINUS)


def _pick(rows: pd.DataFrame, **criteria: str) -> pd.Series:
    """Return the one summary row that matches every criterion."""
    mask = np.ones(len(rows), dtype=bool)
    for column, value in criteria.items():
        mask &= (rows[column] == value).to_numpy()
    matches = rows[mask]
    if len(matches) != 1:
        raise ValueError(
            f"expected one row for {criteria}, got {len(matches)}"
        )
    return matches.iloc[0]


def _estimators(rows: pd.DataFrame) -> list[str]:
    """Return the estimators present, in the reporting order."""
    present = set(rows["estimator"])
    return [estimator for estimator in ESTIMATORS if estimator in present]


def _main_row(
    row: pd.Series, estimator: str, spec: Outcome
) -> tuple[str, ...]:
    """Return one estimator's cells in Tables S1 to S7."""
    return (
        estimator_label(estimator),
        *_bias_cells(row, spec.scale, coverage=False),
        f"{spec.scale * row['rmse']:.2f}",
        f"{100 * row['coverage']:.0f}",
        f"{spec.scale * row['mean_ci_width']:.2f}",
    )


def _bias_cells(
    row: pd.Series, scale: float, coverage: bool = True
) -> tuple[str, ...]:
    """Return bias with its MCSE, relative bias and maybe coverage."""
    cells = (
        f"{signed(scale * row['bias'])} ({scale * row['bias_mcse']:.2f})",
        relative(float(row["relative_bias"])),
    )
    if coverage:
        return (*cells, f"{100 * row['coverage']:.0f}")
    return cells


def _group_sum_row(
    results: SupplementResults, scenario: str, outcome: str, spec: Outcome
) -> tuple[str, ...]:
    """Return the row with the sum over groups, per replication."""
    reps = results.group_replications
    reps = reps[(reps["scenario"] == scenario) & (reps["outcome"] == outcome)]

    def stats(estimator: str, target: str) -> tuple[float, str, str]:
        chosen = reps[
            (reps["estimator"] == estimator) & (reps["target"] == target)
        ]
        sums = chosen.groupby("replication")[["true_effect", "estimate"]].sum()
        truths = spec.scale * sums["true_effect"].astype(float)
        error = spec.scale * sums["estimate"].astype(float) - truths
        truth = float(truths.mean())
        bias = float(error.mean())
        mcse = float(error.std(ddof=1)) / np.sqrt(len(error))
        share = bias / truth if truth != 0 else float("nan")
        return truth, f"{signed(bias)} ({mcse:.2f})", relative(share)

    direct, _, _ = stats(EXACT, "direct")
    total, *exact_total = stats(EXACT, "total")
    _, *stack_direct = stats(LEARNED_STACK, "direct")
    _, *stack_total = stats(LEARNED_STACK, "total")
    return (
        "Sum of groups",
        signed(direct),
        signed(total),
        *exact_total,
        *stack_direct,
        DASH,
        *stack_total,
        DASH,
    )


def _fleet_effects(
    results: SupplementResults, scenario: str, outcome: str, spec: Outcome
) -> str:
    """Return the fleet effect, and its long-run value where it differs."""
    rows = results.summary[
        (results.summary["scenario"] == scenario)
        & (results.summary["outcome"] == outcome)
        & (results.summary["estimator"] == EXACT)
    ]
    short, long = (
        spec.scale * float(_pick(rows, horizon=horizon)["mean_true_effect"])
        for horizon in ("short_run", "long_run")
    )
    text = f"fleet effect {signed(short)} {spec.unit}"
    if signed(long) != signed(short):
        text += f"; {signed(long)} with thermal offers responding"
    return text


def _note(text: str, outcome: str) -> str:
    """Return a table note, with the outcome's extra note if any."""
    extra = NEAR_ZERO_NOTES.get(outcome)
    return f"Note: {text}" + (f" {extra}" if extra else "")


def _replications(summary: pd.DataFrame) -> int:
    """Return the number of replications behind a summary."""
    return int(summary["n_replications"].max())
