"""Run the group-effect and fleet-scaling study and save the results.

Usage::

    uv run python scripts/run_group_and_marginal.py [CONFIG]
        [--scenario NAME] [--replications N] [--workers N] [--out FOLDER]

For one scenario (default S0, see ``batsim.scenarios``), computes each
battery group's true direct and total effects and the true marginal,
direct marginal and average effects per 100 MW at fleet sizes from
0.25 to 2 times today's, and estimates them with bid-based
re-clearing (E4) and the learned supply stack (E3a); see
``batsim.evaluation.group_and_marginal``. Writes, named with today's
date and the scenario: the results of every replication and their
performance summary, for the group effects and for fleet scaling, and
the run's metadata.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import logging
from pathlib import Path

import batsim
from batsim.calibration.market import build_input_days, calibrate_market
from batsim.config import load_config
from batsim.data.prepare import hourly_inputs_path, read_processed
from batsim.evaluation.group_and_marginal import run_group_and_marginal
from batsim.evaluation.metrics import summarise
from batsim.scenarios import SCENARIOS, scenario_config

ROOT = Path(__file__).resolve().parents[1]

GROUP_SUMMARY_BY = ("battery", "outcome", "target", "estimator")
SCALING_SUMMARY_BY = (
    "fleet_factor",
    "outcome",
    "quantity",
    "target",
    "estimator",
)

logger = logging.getLogger("run_group_and_marginal")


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
        "--scenario",
        default="S0",
        choices=SCENARIOS,
        help="scenario to run (default: S0)",
    )
    parser.add_argument(
        "--replications",
        type=int,
        help="number of replications (default: from the configuration)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes to spread replications over (default: 1); "
        "results do not depend on it",
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results",
        type=Path,
        help="output folder (default: results/)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = scenario_config(load_config(args.config), args.scenario)
    processed = read_processed(config.data, ROOT)
    market = calibrate_market(config, processed)
    days = build_input_days(config, processed)
    groups, scaling = run_group_and_marginal(
        config, market, days, args.replications, args.workers
    )

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"{datetime.date.today().isoformat()}_{args.config.stem}"
        f"_{args.scenario}"
    )
    for name, results, by in (
        ("group_effects", groups, GROUP_SUMMARY_BY),
        ("fleet_scaling", scaling, SCALING_SUMMARY_BY),
    ):
        results.to_csv(
            args.out / f"{prefix}_{name}_replications.csv", index=False
        )
        summarise(results, by).to_csv(
            args.out / f"{prefix}_{name}_summary.csv", index=False
        )
    data_file = hourly_inputs_path(config.data, ROOT)
    metadata = {
        "config_file": str(args.config),
        "config_sha256": _sha256(args.config),
        "scenario": args.scenario,
        "data_file": str(data_file.relative_to(ROOT)),
        "data_sha256": _sha256(data_file),
        "base_seed": config.monte_carlo.base_seed,
        "n_replications": int(groups["replication"].nunique()),
        "package_version": batsim.__version__,
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "calibrated_market": dataclasses.asdict(market),
    }
    (args.out / f"{prefix}_group_and_marginal_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
