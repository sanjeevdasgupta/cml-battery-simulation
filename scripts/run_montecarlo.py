"""Run the Monte Carlo study and save the results.

Usage::

    uv run python scripts/run_montecarlo.py [CONFIG] [--scenario NAME]
        [--estimators ID ...] [--replications N] [--workers N]
        [--out FOLDER]

Runs one scenario (default S0, see ``batsim.simulation.scenarios``) and writes
three files to the output folder, named with the configuration and the
scenario (such as ``base_S0``): the result of every replication, the
performance summary, and the run's metadata (time of the run,
configuration and data hashes, seed, package version, and the calibrated
market components). Files of an earlier run of the same configuration
and scenario are replaced; earlier versions are kept by git.
``--replications`` overrides the configured number of replications.
``--estimators`` applies only the named estimators: if the output folder
already holds results of the scenario, their rows replace those
estimators' rows there, the other estimators' rows are kept, and the
update is added to the metadata. Effects of battery groups and of the
marginal MW are run by ``scripts/run_group_and_marginal.py``.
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
from batsim.evaluation.files import (
    REPLICATIONS_SUFFIX,
    replications_path,
    write_replications,
)
from batsim.evaluation.metrics import summarise
from batsim.evaluation.montecarlo import (
    replace_estimators,
    run_monte_carlo,
)
from batsim.simulation.scenarios import SCENARIOS, scenario_config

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
        help="apply only these estimators and replace their rows in "
        "earlier results of the scenario (default: all)",
    )
    parser.add_argument(
        "--replications",
        type=int,
        help="replications (default: as configured)",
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
    if args.replications is not None:
        config = dataclasses.replace(
            config,
            monte_carlo=dataclasses.replace(
                config.monte_carlo, n_replications=args.replications
            ),
        )
    processed = read_processed(config.data, ROOT)
    market = calibrate_market(config, processed)
    days = build_input_days(config, processed)
    results = run_monte_carlo(
        config, market, days, args.estimators, args.workers
    )
    prefix = f"{args.config.stem}_{args.scenario}"
    earlier = replications_path(args.out, prefix)
    if args.estimators is not None and earlier.exists():
        _update(earlier, results, args)
        return
    summary = summarise(results)

    args.out.mkdir(parents=True, exist_ok=True)
    write_replications(results, replications_path(args.out, prefix))
    summary.to_csv(args.out / f"{prefix}_summary.csv", index=False)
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
        Earlier replications file, named ``<prefix>_replications.csv.gz``
        next to ``<prefix>_summary.csv`` and ``<prefix>_metadata.json``.
    results : pandas.DataFrame
        New results of the estimators to replace.
    args : argparse.Namespace
        Parsed arguments, for the configuration file and scenario.
    """
    prefix = replications_csv.name.removesuffix(REPLICATIONS_SUFFIX)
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
    write_replications(updated, replications_csv)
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
