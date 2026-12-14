import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.evaluation.realism import (
    STATISTICS,
    observed_hours,
    price_profiles,
    realism_table,
)
from batsim.inputs.days import InputDays
from batsim.seeds import SeedBundle
from batsim.simulation.run import SimResult, run_simulation


@pytest.fixture(scope="module")
def config(config: SimConfig) -> SimConfig:
    """The base configuration with one-week periods, to keep tests fast."""
    return dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=7)
    )


@pytest.fixture(scope="module")
def results(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> list[SimResult]:
    return [
        run_simulation(config, market, days, SeedBundle.from_seed(seed))
        for seed in (71, 72)
    ]


def test_real_hours_come_from_the_drawn_days(
    results: list[SimResult], hourly: pd.DataFrame
) -> None:
    result = results[0]
    real = observed_hours(result, hourly)
    inputs = result.inputs
    third_day_noon = 2 * 24 + 12
    stamp = pd.Timestamp(inputs.source_days[2]) + pd.Timedelta(hours=12)
    assert real.price_aud_per_mwh[third_day_noon] == pytest.approx(
        hourly.loc[stamp, "price_aud_per_mwh"]
    )
    assert real.import_limit_mw[third_day_noon] == pytest.approx(
        inputs.import_limit_mw[third_day_noon]
    )


def test_table_has_every_statistic(
    results: list[SimResult], hourly: pd.DataFrame
) -> None:
    table = realism_table(results, hourly, observed_cycles_per_day=0.6)
    assert len(table) == len(STATISTICS) + 1
    assert table["simulated"].notna().all()
    shares = table["unit"].str.startswith("share")
    assert table.loc[shares, ["observed", "simulated"]].le(1).all().all()
    assert table.loc[shares, ["observed", "simulated"]].ge(0).all().all()
    cycles = table.set_index("statistic").loc["battery_cycles_per_day"]
    assert cycles["observed"] == 0.6
    assert cycles["targeted"]


def test_price_profiles_cover_every_hour(
    results: list[SimResult], hourly: pd.DataFrame
) -> None:
    profiles = price_profiles(results, hourly)
    assert list(profiles.index) == list(range(24))
    assert list(profiles.columns) == ["observed", "simulated"]
    assert np.all(np.isfinite(profiles.to_numpy()))
