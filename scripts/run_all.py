"""Run the whole study, or part of it, in order.

Usage::

    uv run python scripts/run_all.py [CONFIG]
        [--stages STAGE ...] [--scenarios S0 S6 ...]
        [--estimators ID ...] [--replications N] [--workers N]
        [--out FOLDER] [--quick] [--dry-run]

Runs the scripts of each stage one after another. Every file is named
with the configuration (``base_...`` for ``config/base.yaml``) and
replaces the file of an earlier run; earlier versions are kept by git.
The stages are:

``data``
    Download the raw data and prepare the processed inputs. Takes
    hours and needs ``uv sync --group data``; the processed inputs are
    committed, so this stage is left out unless named.
``tune``
    Compare the estimators' settings on separate replications
    (``tune_estimators.py``).
``simulate``
    The Monte Carlo study of every scenario (``run_montecarlo.py``),
    the group and marginal effects of S0 and S6
    (``run_group_and_marginal.py``) and the realism checks
    (``check_realism.py``).
``outputs``
    Summaries rebuilt from the per-replication results, supplementary tables,
    figures, the paper's figures and, for the
    results the paper reads, the paper and its Supplementary Material.

By default the stages ``tune``, ``simulate`` and ``outputs`` run with
the configured number of replications, which takes several hours.
``--stages outputs`` alone rebuilds the tables, figures and paper from
the committed results, in about a minute.
``--quick`` runs every stage but ``data`` with three replications per
scenario (two for tuning and the realism checks) and writes to
``results/quick/``, to check that the whole pipeline runs. With
``--dry-run`` the commands are printed but not run.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from batsim.simulation.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PAPER = ROOT / "paper" / "dasgupta-final-project.qmd"
SUPPLEMENT = ROOT / "paper" / "dasgupta-final-project-supplementary.qmd"

STAGES = ("data", "tune", "simulate", "outputs")
DEFAULT_STAGES = ("tune", "simulate", "outputs")
GROUP_SCENARIOS = ("S0", "S6")
"""Scenarios whose group and marginal effects are computed."""

QUICK_REPLICATIONS = 3
QUICK_SMALL_REPLICATIONS = 2
"""Replications of ``--quick``: per scenario, and for tuning and the
realism checks."""

logger = logging.getLogger("run_all")


@dataclasses.dataclass(frozen=True)
class Step:
    """One command of the pipeline.

    Attributes
    ----------
    stage : str
        Stage the command belongs to.
    command : tuple of str
        Arguments, the first being the program.
    """

    stage: str
    command: tuple[str, ...]


def paper_prefix(paper: Path = PAPER) -> str:
    """Read the prefix of the result files the paper is rendered from.

    Parameters
    ----------
    paper : Path
        The paper's Quarto file.

    Returns
    -------
    str
        The prefix ``RUN`` set in its setup chunk.
    """
    text = paper.read_text(encoding="utf-8")
    found = re.search(r'^RUN = "([^"]+)"', text, re.MULTILINE)
    if found is None:
        raise SystemExit(f"RUN not found in {paper}")
    return found.group(1)


def _script(name: str, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, str(SCRIPTS / f"{name}.py"), *arguments)


def plan(args: argparse.Namespace) -> list[Step]:
    """List the commands of the chosen stages, in order.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (see :func:`parse_arguments`).

    Returns
    -------
    list of Step
        Commands to run, stage by stage.
    """
    config = str(args.config)
    out = str(args.out)
    workers = ("--workers", str(args.workers))
    replications = (
        ("--replications", str(args.replications))
        if args.replications is not None
        else ()
    )
    small = (
        ("--replications", str(args.small_replications))
        if args.small_replications is not None
        else ()
    )
    steps: list[Step] = []
    if "data" in args.stages:
        steps += [
            Step("data", _script("download_data", config)),
            Step("data", _script("prepare_inputs", config)),
        ]
    if "tune" in args.stages:
        steps.append(
            Step(
                "tune",
                _script(
                    "tune_estimators",
                    config,
                    "--scenarios",
                    *args.scenarios,
                    *small,
                    *workers,
                    "--out",
                    out,
                ),
            )
        )
    if "simulate" in args.stages:
        estimators = (
            ("--estimators", *args.estimators) if args.estimators else ()
        )
        for scenario in args.scenarios:
            steps.append(
                Step(
                    "simulate",
                    _script(
                        "run_montecarlo",
                        config,
                        "--scenario",
                        scenario,
                        *estimators,
                        *replications,
                        *workers,
                        "--out",
                        out,
                    ),
                )
            )
        # Group effects and realism checks do not depend on the
        # estimators chosen, so a run of some estimators leaves them out.
        for scenario in GROUP_SCENARIOS:
            if scenario in args.scenarios and not args.estimators:
                steps.append(
                    Step(
                        "simulate",
                        _script(
                            "run_group_and_marginal",
                            config,
                            "--scenario",
                            scenario,
                            *replications,
                            *workers,
                            "--out",
                            out,
                        ),
                    )
                )
        if not args.estimators:
            steps.append(
                Step(
                    "simulate",
                    _script(
                        "check_realism",
                        config,
                        "--scenarios",
                        *args.scenarios,
                        *small,
                        "--out",
                        out,
                    ),
                )
            )
    if "outputs" in args.stages:
        prefix = args.config.stem
        runs = (prefix, "--results", out)
        figures = args.out / "figures"
        steps += [
            Step(
                "outputs",
                _script("summarise_results", prefix, "--results", out),
            ),
            Step(
                "outputs",
                _script(
                    "write_supplementary_tables",
                    *runs,
                    "--out",
                    str(args.out / "tables"),
                ),
            ),
            Step(
                "outputs",
                _script("plot_results", *runs, "--out", str(figures)),
            ),
            Step(
                "outputs",
                _script(
                    "plot_results",
                    *runs,
                    "--bare",
                    "--out",
                    str(figures / "paper"),
                ),
            ),
        ]
        if prefix == paper_prefix() and args.out == ROOT / "results":
            steps += [
                Step("outputs", ("quarto", "render", str(document)))
                for document in (PAPER, SUPPLEMENT)
            ]
    return steps


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; the command line by default.

    Returns
    -------
    argparse.Namespace
        The arguments, with ``--quick`` expanded into the settings it
        stands for and ``small_replications`` added (the replications
        of tuning and the realism checks, or None for their defaults).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "config",
        nargs="?",
        default=ROOT / "config" / "base.yaml",
        type=Path,
        help="configuration file (default: config/base.yaml)",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        help="stages to run (default: tune simulate outputs)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS),
        choices=SCENARIOS,
        help="scenarios to run (default: all; outputs need all)",
    )
    parser.add_argument(
        "--estimators",
        nargs="+",
        metavar="ID",
        help="estimators of the Monte Carlo study (default: all); their "
        "rows replace those in earlier results, and the group effects "
        "and realism checks are left out",
    )
    parser.add_argument(
        "--replications",
        type=int,
        help="replications per scenario, also for tuning and the "
        "realism checks (default: as configured)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes to spread replications over (default: 1)",
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results",
        type=Path,
        help="results folder (default: results/)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="check the pipeline with a few replications, writing to "
        "results/quick/",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands without running them",
    )
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.small_replications = args.replications
    if args.quick:
        if args.out == ROOT / "results":
            args.out = ROOT / "results" / "quick"
        args.replications = args.replications or QUICK_REPLICATIONS
        args.small_replications = QUICK_SMALL_REPLICATIONS
    if args.stages is None:
        args.stages = list(DEFAULT_STAGES)
    if "outputs" in args.stages and set(args.scenarios) != set(SCENARIOS):
        parser.error(
            "the outputs need every scenario: leave out --scenarios or "
            "the outputs stage"
        )
    if "outputs" in args.stages and args.estimators:
        parser.error(
            "the outputs need every estimator: leave out --estimators or "
            "the outputs stage"
        )
    return args


def main() -> None:
    """Parse arguments and run the chosen stages."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    steps = plan(args)
    for number, step in enumerate(steps, start=1):
        shown = " ".join(
            os.path.relpath(part, ROOT) if part.startswith(str(ROOT)) else part
            for part in step.command[1:]
        )
        logger.info("[%d/%d] %s: %s", number, len(steps), step.stage, shown)
        if args.dry_run:
            continue
        if step.command[0] == "quarto" and shutil.which("quarto") is None:
            logger.info(
                "quarto not found; %s is not rendered",
                os.path.relpath(step.command[2], ROOT),
            )
            continue
        subprocess.run(step.command, check=True, cwd=ROOT)
    if "outputs" in args.stages and not any(
        step.command[0] == "quarto" for step in steps
    ):
        logger.info(
            "The paper reads the results in results/ with the prefix %s "
            "(RUN in %s), so it was not rendered.",
            paper_prefix(),
            os.path.relpath(PAPER, ROOT),
        )


if __name__ == "__main__":
    main()
