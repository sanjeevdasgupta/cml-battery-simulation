"""Switchback experiment: the fleet switched on and off at random.

In a switchback experiment "a firm sequentially exposes an
experimental unit to random treatments" (Bojinov, Simchi-Levi and
Zhao, 2023, Management Science 69(7), 3759-3777). Here the unit is the
market and the treatment is the whole battery fleet: the period is
split into blocks, and in each block the fleet operates or stays idle
with a fixed probability. The run shares the replication's seeds, so
it sees the same weather, outages and forecasts as the factual run.
"""

from __future__ import annotations

import numpy as np

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig, SwitchbackConfig
from batsim.inputs.days import HOURS_PER_DAY, InputDays
from batsim.seeds import SeedBundle
from batsim.simulation.run import SimResult, run_simulation
from batsim.types import BoolArray


def switchback_assignment(
    n_hours: int, design: SwitchbackConfig, rng: np.random.Generator
) -> BoolArray:
    """Draw which hours have the fleet on.

    Parameters
    ----------
    n_hours : int
        Hours in the period.
    design : SwitchbackConfig
        Block length and probability of the fleet being on.
    rng : numpy.random.Generator
        Random stream of the switchback.

    Returns
    -------
    numpy.ndarray of bool
        True in the hours of blocks with the fleet on.
    """
    n_blocks = -(-n_hours // design.block_hours)
    on = rng.random(n_blocks) < design.on_probability
    available: BoolArray = np.repeat(on, design.block_hours)[:n_hours]
    return available


def run_switchback(
    config: SimConfig,
    market: CalibratedMarket,
    days: InputDays,
    seed: int,
) -> SimResult:
    """Simulate a switchback experiment for one replication.

    Parameters
    ----------
    config : SimConfig
        Simulation configuration; ``estimators.switchback`` sets the
        design.
    market : CalibratedMarket
        Calibrated market components.
    days : InputDays
        Historical days the inputs are drawn from.
    seed : int
        Replication seed, shared with the factual run.

    Returns
    -------
    SimResult
        Outcome of the run, with ``fleet_available`` recording the
        assignment.
    """
    seeds = SeedBundle.from_seed(seed)
    n_hours = config.simulation.n_days * HOURS_PER_DAY
    available = switchback_assignment(
        n_hours, config.estimators.switchback, seeds.switchback
    )
    return run_simulation(config, market, days, seeds, available)
