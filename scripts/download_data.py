"""Download the AEMO data used by the study.

Usage::

    uv sync --group data
    uv run python scripts/download_data.py [CONFIG]

Downloads several gigabytes and can take hours. It can be interrupted
and restarted: tables already saved are not downloaded again. Only
needed to rebuild the processed input file from scratch.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from batsim.config import load_config
from batsim.data.download import download_data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Parse arguments and download the data."""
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
    download_data(load_config(args.config).data, ROOT)


if __name__ == "__main__":
    main()
