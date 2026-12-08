import numpy as np
import pandas as pd
import pytest

from batsim.calibration.supply_curve import (
    CUBIC,
    PIECEWISE_LINEAR,
    QUADRATIC,
    fit_price_curve,
    price_statistics,
    thermal_net_load,
)


@pytest.fixture
def hours() -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=24 * 20, freq="h")


@pytest.fixture
def load(hours: pd.DatetimeIndex) -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.uniform(-1500.0, 2500.0, len(hours)), index=hours)


def _day_effects(hours: pd.DatetimeIndex) -> pd.Series:
    day = np.asarray(hours.day_of_year)
    return pd.Series(10.0 * (day % 5), index=hours)


def test_cubic_recovers_coefficient_and_day_effects(
    hours: pd.DatetimeIndex, load: pd.Series
) -> None:
    price = 20.0 * (load / 1000.0) ** 3 + _day_effects(hours)
    fit = fit_price_curve(price, load, CUBIC)
    assert fit.coefficients[0] == pytest.approx(20.0)
    assert fit.residuals.abs().max() == pytest.approx(0.0, abs=1e-8)
    assert fit.r_squared == pytest.approx(1.0)


def test_quadratic_is_signed(hours: pd.DatetimeIndex, load: pd.Series) -> None:
    load_gw = load / 1000.0
    price = 30.0 * np.sign(load_gw) * load_gw**2
    fit = fit_price_curve(price, load, QUADRATIC)
    assert fit.coefficients[0] == pytest.approx(30.0)
    assert fit.curve(np.array([-1000.0]))[0] == pytest.approx(-30.0)


def test_piecewise_linear_is_monotone(
    hours: pd.DatetimeIndex, load: pd.Series
) -> None:
    # A falling price would need negative slopes, which are not allowed.
    price = -0.05 * load + _day_effects(hours)
    fit = fit_price_curve(price, load, PIECEWISE_LINEAR, segments=4)
    assert len(fit.coefficients) == 4
    assert (fit.coefficients >= 0.0).all()
    grid = np.linspace(load.min(), load.max(), 50)
    assert (np.diff(fit.curve(grid)) >= 0.0).all()


def test_piecewise_linear_fits_kinked_curve(
    hours: pd.DatetimeIndex, load: pd.Series
) -> None:
    price = 0.01 * load + 0.2 * np.maximum(load - 1500.0, 0.0)
    fit = fit_price_curve(price, load, PIECEWISE_LINEAR, segments=8)
    assert fit.r_squared > 0.99


def test_mismatched_index_is_rejected(load: pd.Series) -> None:
    with pytest.raises(ValueError, match="share an index"):
        fit_price_curve(load.iloc[1:], load, CUBIC)


def test_unknown_form_is_rejected(load: pd.Series) -> None:
    with pytest.raises(ValueError, match="unknown"):
        fit_price_curve(load, load, "linear")


def test_thermal_net_load_signs() -> None:
    hourly = pd.DataFrame(
        {
            "demand_mw": [1000.0],
            "wind_available_mw": [300.0],
            "solar_available_mw": [100.0],
            "net_interchange_mw": [50.0],
            "battery_charge_mw": [20.0],
            "battery_discharge_mw": [0.0],
        }
    )
    # Exports and battery charging add to what thermal plants must serve.
    assert thermal_net_load(hourly).iloc[0] == pytest.approx(670.0)


def test_price_statistics() -> None:
    hours = pd.date_range("2025-01-01", periods=48, freq="h")
    price = pd.Series(np.r_[np.full(24, 10.0), np.full(24, -5.0)], index=hours)
    price.iloc[3] = 100.0
    stats = price_statistics(price)
    assert stats["max"] == 100.0
    assert stats["min"] == -5.0
    assert stats["mean_daily_spread"] == pytest.approx(45.0)
    assert stats["negative_share"] == pytest.approx(0.5)
