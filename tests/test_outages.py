import dataclasses

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import OutageConfig, SimConfig
from batsim.inputs.days import InputDays
from batsim.inputs.outages import outage_share
from batsim.market.offers import PriceSteps, scaled
from batsim.seeds import SeedBundle
from batsim.simulation.run import run_simulation


@pytest.fixture
def outages(config: SimConfig) -> OutageConfig:
    return dataclasses.replace(config.outages, enabled=True)


def test_long_run_share_matches_the_rates(outages: OutageConfig) -> None:
    capacities = np.full(200, 100.0)
    share = outage_share(capacities, 5000, outages, np.random.default_rng(1))
    expected = (
        outages.full_outage_share
        + (1 - outages.full_outage_share)
        * outages.partial_outage_share
        * outages.partial_derating
    )
    assert share.mean() == pytest.approx(expected, rel=0.05)
    assert np.all((share >= 0) & (share <= 1))


def test_outages_last_about_the_mean_repair_time(
    outages: OutageConfig,
) -> None:
    only_full = dataclasses.replace(outages, partial_outage_share=0.0)
    share = outage_share(
        np.array([1.0]), 200_000, only_full, np.random.default_rng(2)
    )
    out = share > 0.5
    starts = np.count_nonzero(out[1:] & ~out[:-1])
    assert out.sum() / starts == pytest.approx(
        outages.full_mean_repair_hours, rel=0.1
    )


def test_scaled_multiplies_quantities() -> None:
    steps = PriceSteps(np.array([10.0]), np.array([100.0]), np.array(["a"]))
    assert scaled(steps, 0.75).quantities_mw[0] == 75.0
    with pytest.raises(ValueError):
        scaled(steps, -0.1)


def test_outages_shrink_the_thermal_stack(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> None:
    week = dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=7)
    )
    with_outages = dataclasses.replace(
        week, outages=dataclasses.replace(week.outages, enabled=True)
    )
    plain = run_simulation(week, market, days, SeedBundle.from_seed(3))
    hit = run_simulation(with_outages, market, days, SeedBundle.from_seed(3))

    def thermal_mw(offers: PriceSteps) -> float:
        is_thermal = np.char.startswith(offers.owners.astype(str), "thermal")
        return float(offers.quantities_mw[is_thermal].sum())

    before = np.array([thermal_mw(o) for o in plain.offers])
    after = np.array([thermal_mw(o) for o in hit.offers])
    assert np.all(after <= before + 1e-9)
    assert after.mean() < before.mean()
