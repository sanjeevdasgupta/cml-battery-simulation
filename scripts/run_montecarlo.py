"""Run the Monte Carlo study and save the results.

Usage::

    uv run python scripts/run_montecarlo.py [CONFIG] [--scenario NAME]
        [--estimators ID ...] [--battery-effects] [--out FOLDER]
    uv run python scripts/run_montecarlo.py [CONFIG] --scenario NAME
        --estimators ID ... --update REPLICATIONS_CSV

Runs one scenario (default S0, see ``batsim.scenarios``) and writes
three files to the output folder, named with today's date and the
scenario: the result of every replication, the performance summary,
and the run's metadata (configuration and data hashes, seed, package
version, and the calibrated market components). With
``--battery-effects`` it also writes each battery's true direct, total
and spillover effects. ``--estimators`` applies only the named
estimators. With ``--update``, their rows replace those in an earlier
replications file of the same scenario; that file and its summary are
rewritten, and the update is added to its metadata.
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
from batsim.calibration.market import build_input_days, calibrate_market
from batsim.config import load_config
from batsim.data.prepare import hourly_inputs_path, read_processed
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import (
    replace_estimators,
    run_battery_effects,
    run_monte_carlo,
)
from batsim.scenarios import SCENARIOS, scenario_config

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
        "--scenario",
        default="S0",
        choices=SCENARIOS,
        help="scenario to run (default: S0)",
    )
    parser.add_argument(
        "--estimators",
        nargs="+",
        metavar="ID",
        help="apply only these estimators (default: all)",
    )
    parser.add_argument(
        "--update",
        type=Path,
        metavar="REPLICATIONS_CSV",
        help="replace these estimators' rows in an earlier results file",
    )
    parser.add_argument(
        "--battery-effects",
        action="store_true",
        help="also compute each battery's direct and spillover effects",
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results",
        type=Path,
        help="output folder (default: results/)",
    )
    args = parser.parse_args()
    if args.update is not None and (
        args.estimators is None or args.battery_effects
    ):
        parser.error("--update needs --estimators and no --battery-effects")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = scenario_config(load_config(args.config), args.scenario)
    processed = read_processed(config.data, ROOT)
    market = calibrate_market(config, processed)
    days = build_input_days(config, processed)
    results = run_monte_carlo(config, market, days, args.estimators)
    if args.update is not None:
        _update(args.update, results, args)
        return
    summary = summarise(results)

    args.out.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"{datetime.date.today().isoformat()}_{args.config.stem}"
        f"_{args.scenario}"
    )
    results.to_csv(args.out / f"{prefix}_replications.csv", index=False)
    summary.to_csv(args.out / f"{prefix}_summary.csv", index=False)
    if args.battery_effects:
        run_battery_effects(config, market, days).to_csv(
            args.out / f"{prefix}_battery_effects.csv", index=False
        )
    data_file = hourly_inputs_path(config.data, ROOT)
    metadata = {
        "config_file": str(args.config),
        "config_sha256": _sha256(args.config),
        "scenario": args.scenario,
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


def _update(
    replications_csv: Path, results: pd.DataFrame, args: argparse.Namespace
) -> None:
    """Replace estimators' rows in earlier results and rewrite them.

    Parameters
    ----------
    replications_csv : Path
        Earlier replications file, named ``<prefix>_replications.csv``
        next to ``<prefix>_summary.csv`` and ``<prefix>_metadata.json``.
    results : pandas.DataFrame
        New results of the estimators to replace.
    args : argparse.Namespace
        Parsed arguments, for the configuration file and scenario.
    """
    prefix = replications_csv.name.removesuffix("_replications.csv")
    folder = replications_csv.parent
    metadata_file = folder / f"{prefix}_metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata["scenario"] != args.scenario:
        raise SystemExit(
            f"{replications_csv} is from scenario {metadata['scenario']}, "
            f"not {args.scenario}"
        )
    updated = replace_estimators(pd.read_csv(replications_csv), results)
    summary = summarise(updated)
    updated.to_csv(replications_csv, index=False)
    summary.to_csv(folder / f"{prefix}_summary.csv", index=False)
    metadata.setdefault("updates", []).append(
        {
            "estimators": sorted(set(results["estimator"])),
            "config_file": str(args.config),
            "config_sha256": _sha256(args.config),
            "package_version": batsim.__version__,
            "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
    )
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("\n%s", _readable(summary))


def _sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _readable(summary: pd.DataFrame) -> str:
    """Format the main columns of the summary for the console."""
    columns = [
        "outcome",
        "horizon",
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
