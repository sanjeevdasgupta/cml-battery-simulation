"""Draw the study's figures from the result files.

Usage::

    uv run python scripts/plot_results.py [PREFIX] [--bare]
        [--results FOLDER] [--out FOLDER]

PREFIX is the name of the configuration the results were run with
(default: ``base``). Reads the main study's summaries of every scenario
and, for the deep-dive scenario (S6), its replications and the
group-effect and fleet-scaling results; see
``batsim.evaluation.figures``. Also draws the schematic of price setting
with and without batteries (``batsim.evaluation.schematic``), which does
not depend on the results. Writes one PNG file per figure, named with
the prefix; with ``--bare``, without headlines and footnotes, as used in
the paper.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from batsim.evaluation.figures import load_results, save_figures
from batsim.evaluation.schematic import save_schematic

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("plot_results")


def main() -> None:
    """Parse arguments, draw the figures and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "prefix",
        nargs="?",
        default="base",
        help="prefix of the result files: the name of the configuration "
        "they were run with (default: base)",
    )
    parser.add_argument(
        "--bare",
        action="store_true",
        help="leave out headlines and footnotes, for the paper",
    )
    parser.add_argument(
        "--results",
        default=ROOT / "results",
        type=Path,
        help="folder with the result files (default: results/)",
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results" / "figures",
        type=Path,
        help="output folder (default: results/figures/)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = load_results(args.results, args.prefix)
    paths = [
        save_schematic(args.out, args.prefix, args.bare),
        *save_figures(results, args.out, args.prefix, args.bare),
    ]
    for path in paths:
        logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
