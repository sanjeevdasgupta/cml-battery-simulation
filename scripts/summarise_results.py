"""Rebuild every summary from the per-replication results.

Usage::

    uv run python scripts/summarise_results.py [PREFIX] [--results FOLDER]

PREFIX is the name of the configuration the results were run with
(default: ``base``). Reads every ``<PREFIX>_..._replications.csv.gz``
file in the results folder and writes its summary next to it, as the
scripts that ran the replications do: the performance measures of the
main study, the group effects and fleet scaling
(``batsim.evaluation.metrics``) and the ranking of the tuning
(``batsim.evaluation.tuning``). A change to how results are summarised
thus needs no new simulation.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from batsim.evaluation.files import REPLICATIONS_SUFFIX
from batsim.evaluation.group_and_marginal import (
    GROUP_SUMMARY_BY,
    SCALING_SUMMARY_BY,
)
from batsim.evaluation.metrics import summarise
from batsim.evaluation.tuning import tuning_summary

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("summarise_results")


def summary_of(name: str, results: pd.DataFrame) -> pd.DataFrame:
    """Summarise one file of per-replication results.

    Parameters
    ----------
    name : str
        File name, which says what the results are.
    results : pandas.DataFrame
        The file's contents.

    Returns
    -------
    pandas.DataFrame
        The summary the script that wrote the file writes.
    """
    if name.endswith(f"_tuning{REPLICATIONS_SUFFIX}"):
        return tuning_summary(results)
    if name.endswith(f"_group_effects{REPLICATIONS_SUFFIX}"):
        return summarise(results, GROUP_SUMMARY_BY)
    if name.endswith(f"_fleet_scaling{REPLICATIONS_SUFFIX}"):
        return summarise(results, SCALING_SUMMARY_BY)
    return summarise(results)


def main() -> None:
    """Parse arguments and rewrite the summaries."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "prefix",
        nargs="?",
        default="base",
        help="prefix of the result files: the name of the configuration "
        "they were run with (default: base)",
    )
    parser.add_argument(
        "--results",
        default=ROOT / "results",
        type=Path,
        help="folder with the result files (default: results/)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = sorted(args.results.glob(f"{args.prefix}_*{REPLICATIONS_SUFFIX}"))
    if not paths:
        raise SystemExit(f"no {args.prefix}_* results in {args.results}")
    for path in paths:
        summary = summary_of(path.name, pd.read_csv(path))
        out = path.with_name(
            path.name.removesuffix(REPLICATIONS_SUFFIX) + "_summary.csv"
        )
        summary.to_csv(out, index=False)
        logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
