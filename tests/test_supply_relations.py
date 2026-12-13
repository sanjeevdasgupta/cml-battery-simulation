import numpy as np
import pytest

from batsim.estimators.regimes import supply_regimes
from batsim.estimators.thermal_supply import fit_thermal_supply
from batsim.types import FloatArray, IntArray


def _two_curves(
    shift_day: int | None, n_days: int = 42
) -> tuple[FloatArray, FloatArray, IntArray]:
    rng = np.random.default_rng(3)
    n = 24 * n_days
    day = np.arange(n) // 24
    load = rng.uniform(300.0, 1500.0, n)
    price = 20.0 + 0.1 * load + rng.normal(0.0, 2.0, n)
    if shift_day is not None:
        later = day >= shift_day
        price[later] = 80.0 + 0.3 * load[later] + rng.normal(0, 2, later.sum())
    return price, load, day


def test_regimes_find_a_change_in_the_supply_curve() -> None:
    price, load, day = _two_curves(shift_day=21)
    regime = supply_regimes(price, load, day, min_days=7)
    assert regime.max() == 1
    assert np.all(regime[day < 21] == 0)
    assert np.all(regime[day >= 21] == 1)


def test_regimes_keep_one_curve_when_supply_is_stable() -> None:
    price, load, day = _two_curves(shift_day=None)
    assert supply_regimes(price, load, day, min_days=7).max() == 0


def test_regimes_need_room_for_two() -> None:
    price, load, day = _two_curves(shift_day=None, n_days=10)
    assert supply_regimes(price, load, day, min_days=7).max() == 0


def _ramping_market() -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
    # Thermal output follows a random walk; the price rises with output
    # and falls with last hour's output: 50 + 0.1 * (output - 0.4 * lag).
    rng = np.random.default_rng(4)
    n = 24 * 28
    output = np.clip(
        800.0 + np.cumsum(rng.normal(0.0, 40.0, n)), 100.0, 2000.0
    )
    lag = np.concatenate([[output[0]], output[:-1]])
    price = 50.0 + 0.1 * (output - 0.4 * lag) + rng.normal(0.0, 1.0, n)
    return price, output, lag, np.arange(n) // 24


def test_thermal_supply_recovers_ramping() -> None:
    price, output, lag, day = _ramping_market()
    supply = fit_thermal_supply(price, output, lag, day, 7, 4, "price")
    assert supply.ramping == pytest.approx(0.4, abs=0.05)
    assert supply.uses_lag


@pytest.mark.parametrize("shock", ["price", "capacity"])
def test_thermal_supply_passes_through_observed_prices(shock: str) -> None:
    price, output, lag, day = _ramping_market()
    supply = fit_thermal_supply(price, output, lag, day, 7, 4, shock)
    assert supply.offered(price, lag) == pytest.approx(output, abs=0.5)


def test_thermal_supply_rejects_an_unknown_shock() -> None:
    price, output, lag, day = _ramping_market()
    with pytest.raises(ValueError, match="shock"):
        fit_thermal_supply(price, output, lag, day, 7, 4, "other")
