"""Fit the batteries' cost of cycling to the real fleet's cycling.

Usage::

    uv run python scripts/calibrate_battery_cycling.py [CONFIG] [--reserves]

Measures the real fleet's equivalent full cycles per day over the
configured period, finds the cost of cycling at which the simulated
fleet cycles as often, and prints both. The fitted value is then set
as ``battery_fleet.degradation_cost_aud_per_mwh`` in the
configuration. With ``--reserves``, batteries also sell reserves
(scenario S3) and the value is set as
``reserves.degradation_cost_aud_per_mwh``.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from batsim.calibration.cycling import (
    fit_cycling_cost,
    observed_cycles_per_day,
)
from batsim.calibration.market import build_input_days, calibrate_market
from batsim.config import load_config
from batsim.data.prepare import read_processed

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
    parser.add_argument(
        "--reserves",
        action="store_true",
        help="fit with batteries also selling reserves (scenario S3)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.reserves:
        config = dataclasses.replace(
            config,
            reserves=dataclasses.replace(config.reserves, enabled=True),
        )
    processed = read_processed(config.data, ROOT)
    settings = config.cycling_calibration
    target = observed_cycles_per_day(
        processed.hourly,
        processed.units,
        settings.observed_start,
        settings.observed_end,
    )
    market = calibrate_market(config, processed)
    days = build_input_days(config, processed)
    cost, cycles = fit_cycling_cost(config, market, days, target)
    print(f"Observed cycles per day: {target:.3f}")
    print(f"Fitted cost of cycling:  {cost:.1f} AUD/MWh discharged")
    print(f"Simulated cycles per day at that cost: {cycles:.3f}")
    section = "reserves" if config.reserves.enabled else "battery_fleet"
    print(f"Set it as {section}.degradation_cost_aud_per_mwh")


if __name__ == "__main__":
    main()
