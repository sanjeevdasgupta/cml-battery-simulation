"""Compare simulated scenarios with the real market.

Usage::

    uv run python scripts/check_realism.py [CONFIG] [--scenarios S0 S3]
        [--replications N] [--out FOLDER]

For each scenario (default: all), simulates ``N`` periods with the
Monte Carlo seeds and compares market statistics with the real ones on
the same historical days (see ``batsim.evaluation.realism``). Writes
the comparison and the hourly price profiles to the output folder,
named with today's date.
"""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path

import pandas as pd

from batsim.calibration.cycling import observed_cycles_per_day
from batsim.calibration.market import build_input_days, calibrate_market
from batsim.config import load_config
from batsim.data.prepare import read_processed
from batsim.evaluation.realism import price_profiles, realism_table
from batsim.scenarios import SCENARIOS, scenario_config
from batsim.seeds import SeedBundle, replication_seed
from batsim.simulate import run_simulation

ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("check_realism")


def main() -> None:
    """Parse arguments, run the scenarios and write the comparison."""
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
        help="scenarios to check (default: all)",
    )
    parser.add_argument(
        "--replications",
        default=8,
        type=int,
        help="simulated periods per scenario (default: 8)",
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
    processed = read_processed(base.data, ROOT)
    settings = base.cycling_calibration
    observed_cycles = observed_cycles_per_day(
        processed.hourly,
        processed.units,
        settings.observed_start,
        settings.observed_end,
    )
    tables = []
    profiles = []
    for scenario in args.scenarios:
        config = scenario_config(base, scenario)
        market = calibrate_market(config, processed)
        days = build_input_days(config, processed)
        results = []
        for replication in range(args.replications):
            logger.info(
                "%s: period %d of %d",
                scenario,
                replication + 1,
                args.replications,
            )
            seed = replication_seed(config.monte_carlo.base_seed, replication)
            results.append(
                run_simulation(
                    config, market, days, SeedBundle.from_seed(seed)
                )
            )
        tables.append(
            realism_table(results, processed.hourly, observed_cycles).assign(
                scenario=scenario
            )
        )
        profiles.append(
            price_profiles(results, processed.hourly).assign(scenario=scenario)
        )

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.date.today().isoformat()}_{args.config.stem}"
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(args.out / f"{prefix}_realism.csv", index=False)
    pd.concat(profiles).to_csv(args.out / f"{prefix}_price_profiles.csv")
    logger.info(
        "\n%s",
        table.pivot_table(
            index=["statistic", "targeted"],
            columns="scenario",
            values="simulated",
            sort=False,
        )
        .join(
            table.groupby("statistic", sort=False)["observed"].first(),
            on="statistic",
        )
        .to_string(float_format="%.3f"),
    )


if __name__ == "__main__":
    main()
