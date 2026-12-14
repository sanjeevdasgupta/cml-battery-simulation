"""Write the tables of the Supplementary Material as CSV files.

Usage::

    uv run python scripts/write_supplementary_tables.py [PREFIX]
        [--results FOLDER] [--out FOLDER]

PREFIX is the name of the configuration the results were run with
(default: ``base``). Reads the main study's summaries of every scenario
and the group-effect and fleet-scaling results of S0 and S6; see
``batsim.reporting.tables``. Writes one CSV file per table, with every
number formatted as reported, and one text file with the section
introductions, table titles and notes, all named with the prefix.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from batsim.reporting.tables import (
    load_supplement_results,
    supplement_sections,
    write_tables,
)

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("write_supplementary_tables")


def main() -> None:
    """Parse arguments, build the tables and write them."""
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
    parser.add_argument(
        "--out",
        default=ROOT / "results" / "tables",
        type=Path,
        help="output folder (default: results/tables/)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    sections = supplement_sections(
        load_supplement_results(args.results, args.prefix)
    )
    paths = write_tables(sections, args.out, args.prefix)
    logger.info("wrote %d files to %s", len(paths), args.out)


if __name__ == "__main__":
    main()
