import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.market.offers import (
    PriceSteps,
    ThermalBlock,
    combine,
    moved_horizontally,
    renewable_offers,
    shifted,
    thermal_offers,
)


def test_thermal_offers_keep_capacity_and_average_price() -> None:
    block = ThermalBlock("thermal_1", 400.0, 70.0, 90.0)
    offers = thermal_offers([block], steps_per_block=10)
    assert len(offers) == 10
    assert offers.quantities_mw.sum() == pytest.approx(400.0)
    assert offers.prices_aud_per_mwh.mean() == pytest.approx(80.0)
    assert np.all(np.diff(offers.prices_aud_per_mwh) > 0)
    assert set(offers.owners) == {"thermal_1"}


def test_flat_block_is_offered_at_one_price() -> None:
    offers = thermal_offers([ThermalBlock("flat", 100.0, 129.0, 129.0)], 4)
    assert np.all(offers.prices_aud_per_mwh == 129.0)


@pytest.mark.parametrize(
    ("capacity", "start", "end"), [(0.0, 10.0, 20.0), (50.0, 20.0, 10.0)]
)
def test_invalid_block_is_rejected(
    capacity: float, start: float, end: float
) -> None:
    with pytest.raises(ValueError):
        ThermalBlock("bad", capacity, start, end)


def test_calibrated_stack_covers_thermal_capacity(
    config: SimConfig, market: CalibratedMarket
) -> None:
    offers = thermal_offers(market.thermal.blocks, 10)
    total = offers.quantities_mw.sum() + market.thermal.must_run_mw
    assert total == pytest.approx(config.thermal_supply.capacity_mw)


def test_renewable_offers_follow_each_curve() -> None:
    offers = renewable_offers(
        800.0, 400.0, [-1200.0, -30.0], [-50.0, 25000.0], -1000.0, 20300.0
    )
    wind = offers.owners == "wind"
    solar = offers.owners == "solar"
    np.testing.assert_allclose(offers.quantities_mw[wind], [400.0, 400.0])
    np.testing.assert_allclose(offers.quantities_mw[solar], [200.0, 200.0])
    # Prices outside the floor and cap are kept within them.
    np.testing.assert_allclose(
        offers.prices_aud_per_mwh[wind], [-1000.0, -30.0]
    )
    np.testing.assert_allclose(
        offers.prices_aud_per_mwh[solar], [-50.0, 20300.0]
    )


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


def test_shifted_moves_every_price_within_limits() -> None:
    steps = PriceSteps(
        np.array([-990.0, 50.0, 20000.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array(["a", "b", "c"]),
    )
    up = shifted(steps, 500.0, -1000.0, 20300.0)
    np.testing.assert_allclose(up.prices_aud_per_mwh, [-490.0, 550.0, 20300.0])
    down = shifted(steps, -100.0, -1000.0, 20300.0)
    np.testing.assert_allclose(
        down.prices_aud_per_mwh, [-1000.0, -50.0, 19900.0]
    )
    np.testing.assert_allclose(down.quantities_mw, steps.quantities_mw)


def test_moving_the_stack_right_adds_cheap_and_drops_dear_capacity() -> None:
    steps = PriceSteps(
        np.array([50.0, 10.0, 100.0]),
        np.array([100.0, 100.0, 100.0]),
        np.array(["b", "a", "c"]),
    )
    moved = moved_horizontally(steps, 150.0)
    np.testing.assert_allclose(moved.prices_aud_per_mwh, [10, 10, 50, 100])
    np.testing.assert_allclose(moved.quantities_mw, [150, 100, 50, 0])
    assert moved.owners[0] == "a"
    left = moved_horizontally(steps, -150.0)
    np.testing.assert_allclose(left.quantities_mw, [0, 50, 100])
    assert moved_horizontally(steps, 0.0) is steps
