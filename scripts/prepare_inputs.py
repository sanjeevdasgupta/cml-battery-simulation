"""Build the hourly input file from the downloaded AEMO data.

Usage::

    uv sync --group data
    uv run python scripts/prepare_inputs.py [CONFIG]

Reads the extracts saved by ``download_data.py`` and AEMO's
registration list, and writes to the processed data folder: the hourly
inputs, the list of units with their category, and a monthly coverage
report.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from batsim.config import load_config
from batsim.data.prepare import prepare_inputs

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Parse arguments and build the processed data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config",
        nargs="?",
        default=ROOT / "config" / "base.yaml",
        type=Path,
        help="configuration file (default: config/base.yaml)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare_inputs(load_config(args.config).data, ROOT)


if __name__ == "__main__":
    main()
