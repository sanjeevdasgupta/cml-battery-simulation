"""Write the appendix tables of one run as CSV files.

Usage::

    uv run python scripts/write_appendix_tables.py RUN
        [--extensions-run RUN] [--results FOLDER] [--out FOLDER]

RUN is the prefix shared by the run's result files, such as
``2026-12-12_base``; ``--extensions-run`` names the prefix of the
group-effect and fleet-scaling files when they come from another run.
Reads the main study's summaries of every scenario and the group-effect
and fleet-scaling results of S0 and S6; see
``batsim.evaluation.tables``. Writes one CSV file per table, with every
number formatted as reported, and one text file with the section
introductions, table titles and notes, all named with the run's prefix.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from batsim.evaluation.tables import (
    appendix_sections,
    load_appendix_results,
    write_tables,
)

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("write_appendix_tables")


def main() -> None:
    """Parse arguments, build the tables and write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run",
        help="prefix of the run's result files, such as 2026-12-12_base",
    )
    parser.add_argument(
        "--extensions-run",
        help="prefix of the group-effect and fleet-scaling files, when "
        "they come from a separate run (default: RUN)",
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

    sections = appendix_sections(
        load_appendix_results(args.results, args.run, args.extensions_run)
    )
    paths = write_tables(sections, args.out, args.run)
    logger.info("wrote %d files to %s", len(paths), args.out)


if __name__ == "__main__":
    main()
