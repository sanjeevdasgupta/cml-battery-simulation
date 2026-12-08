"""Fit the price curve of thermal net load over the data period.

Usage::

    uv run python scripts/calibrate_supply_curve.py [CONFIG] [--out DIR]

Fits the cubic, quadratic and piecewise-linear price curves with day
fixed effects to the data period, prints their fit statistics
next to the observed prices, and writes two files to the output
folder, named with today's date: the statistics, and the fitted
coefficients with their segment breakpoints.
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import pandas as pd

from batsim.calibration.supply_curve import (
    CUBIC,
    PIECEWISE_LINEAR,
    QUADRATIC,
    fit_price_curve,
    price_statistics,
    thermal_net_load,
)
from batsim.config import load_config
from batsim.data.prepare import data_period, read_hourly_inputs

ROOT = Path(__file__).resolve().parents[1]
FORMS = (CUBIC, QUADRATIC, PIECEWISE_LINEAR)


def main() -> None:
    """Parse arguments, fit the curves and write the results."""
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
        default=ROOT / "results" / "calibration",
        type=Path,
        help="output folder (default: results/calibration/)",
    )
    args = parser.parse_args()
    data = load_config(args.config).data

    hourly = read_hourly_inputs(data, ROOT)
    period = data_period(hourly, data)
    price = period["price_aud_per_mwh"]
    load = thermal_net_load(period)

    fits = {form: fit_price_curve(price, load, form) for form in FORMS}
    statistics = pd.DataFrame(
        {"observed": price_statistics(price)}
        | {form: price_statistics(fit.fitted) for form, fit in fits.items()}
    ).T
    statistics["r_squared"] = pd.Series(
        {form: fit.r_squared for form, fit in fits.items()}
    )
    coefficients = pd.concat(
        [
            pd.DataFrame(
                {
                    "form": form,
                    "coefficient": fit.coefficients,
                    "segment_from_gw": (
                        fit.breakpoints_gw[:-1]
                        if len(fit.breakpoints_gw)
                        else float("nan")
                    ),
                    "segment_to_gw": (
                        fit.breakpoints_gw[1:]
                        if len(fit.breakpoints_gw)
                        else float("nan")
                    ),
                }
            )
            for form, fit in fits.items()
        ],
        ignore_index=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.date.today().isoformat()}_supply_curve"
    statistics.to_csv(args.out / f"{prefix}_statistics.csv")
    coefficients.to_csv(args.out / f"{prefix}_coefficients.csv", index=False)
    print(f"Data period {data.period_start} to {data.period_end}")
    print(statistics.round(3).to_string())


if __name__ == "__main__":
    main()
