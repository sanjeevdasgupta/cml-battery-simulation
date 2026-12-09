"""Run the Monte Carlo study and save the results.

Usage::

    uv run python scripts/run_montecarlo.py [CONFIG] [--out FOLDER]

Writes three files to the output folder, named with today's date:
the result of every replication, the performance summary, and the
run's metadata (configuration and data hashes, seed, package version,
and the calibrated market components).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

import batsim
from batsim.calibration.market import calibrate_market
from batsim.config import load_config
from batsim.data.prepare import (
    hourly_inputs_path,
    read_hourly_inputs,
    read_units,
)
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import run_monte_carlo
from batsim.inputs.days import load_input_days

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("run_montecarlo")


def main() -> None:
    """Parse arguments, run the study and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config",
        nargs="?",
        default=ROOT / "config" / "base.yaml",
        type=Path,
        help="configuration file (default: config/base.yaml)",
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results",
        type=Path,
        help="output folder (default: results/)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config(args.config)
    hourly = read_hourly_inputs(config.data, ROOT)
    market = calibrate_market(config, hourly, read_units(config.data, ROOT))
    days = load_input_days(hourly, config.data, config.simulation.n_days)
    results = run_monte_carlo(config, market, days)
    summary = summarise(results)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.date.today().isoformat()}_{args.config.stem}"
    results.to_csv(args.out / f"{prefix}_replications.csv", index=False)
    summary.to_csv(args.out / f"{prefix}_summary.csv", index=False)
    data_file = hourly_inputs_path(config.data, ROOT)
    metadata = {
        "config_file": str(args.config),
        "config_sha256": _sha256(args.config),
        "data_file": str(data_file.relative_to(ROOT)),
        "data_sha256": _sha256(data_file),
        "base_seed": config.monte_carlo.base_seed,
        "n_replications": config.monte_carlo.n_replications,
        "package_version": batsim.__version__,
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "calibrated_market": dataclasses.asdict(market),
    }
    (args.out / f"{prefix}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("\n%s", _readable(summary))


def _sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _readable(summary: pd.DataFrame) -> str:
    """Format the main columns of the summary for the console."""
    columns = [
        "outcome",
        "estimator",
        "mean_true_effect",
        "mean_estimate",
        "bias",
        "bias_mcse",
        "rmse",
        "coverage",
    ]
    return summary[columns].to_string(index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
