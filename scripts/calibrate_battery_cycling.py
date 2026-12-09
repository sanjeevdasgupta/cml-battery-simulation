"""Fit the batteries' cost of cycling to the real fleet's cycling.

Usage::

    uv run python scripts/calibrate_battery_cycling.py [CONFIG]

Measures the real fleet's equivalent full cycles per day over the
configured period, finds the cost of cycling at which the simulated
fleet cycles as often, and prints both. The fitted value is then set
as ``battery_fleet.degradation_cost_aud_per_mwh`` in the
configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from batsim.calibration.cycling import (
    fit_cycling_cost,
    observed_cycles_per_day,
)
from batsim.calibration.market import calibrate_market
from batsim.config import load_config
from batsim.data.prepare import read_processed
from batsim.inputs.days import load_input_days

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Parse arguments, fit the cost and print the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config",
        nargs="?",
        default=ROOT / "config" / "base.yaml",
        type=Path,
        help="configuration file (default: config/base.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    processed = read_processed(config.data, ROOT)
    settings = config.cycling_calibration
    target = observed_cycles_per_day(
        processed.hourly,
        processed.units,
        settings.observed_start,
        settings.observed_end,
    )
    market = calibrate_market(config, processed)
    days = load_input_days(
        processed.hourly, config.data, config.simulation.n_days
    )
    cost, cycles = fit_cycling_cost(config, market, days, target)
    print(f"Observed cycles per day: {target:.3f}")
    print(f"Fitted cost of cycling:  {cost:.1f} AUD/MWh discharged")
    print(f"Simulated cycles per day at that cost: {cycles:.3f}")


if __name__ == "__main__":
    main()
