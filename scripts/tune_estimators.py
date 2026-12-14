"""Choose the estimators' free settings on separate replications.

Usage::

    uv run python scripts/tune_estimators.py [CONFIG]
        [--scenarios S0 S6] [--replications N] [--workers N]
        [--out FOLDER]

Compares settings of the load-based machine learning (E2a, E2b) and
learned supply stack (E3) estimators on replications whose seeds the
Monte Carlo study does not use, in every scenario (default: all). Each
replication is simulated once and every setting is applied to it;
settings are ranked by root mean squared error within each estimator
(see ``batsim.evaluation.tuning``). Writes the estimates of every
replication and the ranking to the output folder, named with the
configuration.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from batsim.calibration.market import build_input_days, calibrate_market
from batsim.config import load_config
from batsim.data.prepare import read_processed
from batsim.evaluation.files import replications_path, write_replications
from batsim.evaluation.tuning import run_tuning, tuning_summary
from batsim.simulation.scenarios import SCENARIOS, scenario_config

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("tune_estimators")


def main() -> None:
    """Parse arguments, compare the settings and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config",
        nargs="?",
        default=ROOT / "config" / "base.yaml",
        type=Path,
        help="configuration file (default: config/base.yaml)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS),
        choices=SCENARIOS,
        help="scenarios to compare the settings in (default: all)",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=20,
        help="tuning replications per scenario (default: 20)",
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

    base = load_config(args.config)
    frames = []
    for scenario in args.scenarios:
        logger.info("scenario %s", scenario)
        config = scenario_config(base, scenario)
        processed = read_processed(config.data, ROOT)
        market = calibrate_market(config, processed)
        days = build_input_days(config, processed)
        frames.append(
            run_tuning(
                config, market, days, args.replications, args.workers
            ).assign(scenario=scenario)
        )
    results = pd.concat(frames, ignore_index=True)
    summary = tuning_summary(results)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.config.stem}_tuning"
    write_replications(results, replications_path(args.out, prefix))
    summary.to_csv(args.out / f"{prefix}_summary.csv", index=False)
    logger.info("\n%s", summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
