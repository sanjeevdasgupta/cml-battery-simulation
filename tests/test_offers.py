from pathlib import Path

import numpy as np
import pytest

from batsim.config import RenewableConfig, ThermalBlock, load_config
from batsim.market.offers import (
    PriceSteps,
    combine,
    must_run_output_mw,
    renewable_offers,
    thermal_offers,
)

BASE = Path(__file__).resolve().parents[1] / "config" / "base.yaml"


def test_thermal_offers_keep_capacity_and_average_cost() -> None:
    block = ThermalBlock("ccgt", 400.0, 0.0, 70.0, 20.0)
    offers = thermal_offers([block], steps_per_block=10)
    assert len(offers) == 10
    assert offers.quantities_mw.sum() == pytest.approx(400.0)
    assert offers.prices_aud_per_mwh.mean() == pytest.approx(80.0)
    assert np.all(np.diff(offers.prices_aud_per_mwh) > 0)
    assert set(offers.owners) == {"ccgt"}


def test_minimum_output_not_offered() -> None:
    block = ThermalBlock("must_run", 200.0, 100.0, 40.0, 10.0)
    offers = thermal_offers([block], steps_per_block=5)
    assert offers.quantities_mw.sum() == pytest.approx(100.0)
    # The offered part covers output from 100 to 200 MW, so its
    # average marginal cost is the cost at 150 MW: 40 + 10 * 0.75.
    assert offers.prices_aud_per_mwh.mean() == pytest.approx(47.5)
    assert must_run_output_mw([block]) == 100.0


def test_thermal_offers_for_whole_fleet() -> None:
    config = load_config(BASE)
    offers = thermal_offers(config.thermal_blocks, config.thermal_offer_steps)
    total = sum(block.capacity_mw for block in config.thermal_blocks)
    must_run = must_run_output_mw(config.thermal_blocks)
    assert offers.quantities_mw.sum() + must_run == pytest.approx(total)


def test_renewable_offers_split_by_floor_share() -> None:
    renewables = RenewableConfig(
        floor_share=0.25, offer_price_aud_per_mwh=-30.0
    )
    offers = renewable_offers(800.0, 400.0, renewables, -1000.0)
    wind = offers.owners == "wind"
    solar = offers.owners == "solar"
    assert offers.quantities_mw[wind].sum() == pytest.approx(800.0)
    assert offers.quantities_mw[solar].sum() == pytest.approx(400.0)
    at_floor = offers.prices_aud_per_mwh == -1000.0
    assert offers.quantities_mw[at_floor].sum() == pytest.approx(300.0)


def test_combine_keeps_all_steps() -> None:
    first = PriceSteps(np.array([10.0]), np.array([5.0]), np.array(["a"]))
    second = PriceSteps(np.array([20.0]), np.array([7.0]), np.array(["b"]))
    joined = combine([first, second])
    assert len(joined) == 2
    assert list(joined.owners) == ["a", "b"]
    assert len(combine([])) == 0


def test_mismatched_or_negative_steps_rejected() -> None:
    with pytest.raises(ValueError, match="must match"):
        PriceSteps(np.array([1.0, 2.0]), np.array([1.0]), np.array(["a"]))
    with pytest.raises(ValueError, match="non-negative"):
        PriceSteps(np.array([1.0]), np.array([-1.0]), np.array(["a"]))
