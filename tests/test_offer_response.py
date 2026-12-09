import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.offer_response import (
    OfferResponse,
    calibrate_offer_response,
)
from batsim.config import OfferResponseConfig

SETTINGS = OfferResponseConfig(
    enabled=True, n_groups=4, cheap_price_aud_per_mwh=300.0, max_iterations=5
)


def _toy_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    hours = pd.date_range("2025-01-01", periods=8, freq="h")
    hourly = pd.DataFrame(
        {
            "forecast_demand_mw": [
                900.0,
                1000,
                1100,
                1200,
                1300,
                1400,
                1500,
                1600,
            ],
            "forecast_wind_available_mw": 300.0,
            "forecast_solar_available_mw": 100.0,
            "battery_discharge_mw": 0.0,
            "battery_charge_mw": [0.0, 0, 0, 0, 0, 0, 0, 1000],
        },
        index=hours,
    )
    offers = pd.DataFrame(
        {
            "offered_at_or_below_300_mw": [
                0.0,
                100,
                200,
                300,
                400,
                500,
                600,
                50,
            ]
        },
        index=hours,
    )
    return hourly, offers


def test_shifts_follow_cheap_capacity_and_average_zero() -> None:
    hourly, offers = _toy_data()
    response = calibrate_offer_response(hourly, offers, SETTINGS)
    assert len(response.shifts_mw) == 4
    assert sum(response.shifts_mw) == pytest.approx(0.0)
    # Group medians 50, 250, 450 and 325 MW around their mean of
    # 268.75 MW. Charging in the last hour raises its residual demand
    # above all others, so its low capacity falls into the top group.
    assert response.shifts_mw == pytest.approx(
        (-218.75, -18.75, 181.25, 56.25)
    )


def test_shift_is_looked_up_by_group() -> None:
    response = OfferResponse((100.0, 200.0), (-10.0, 0.0, 10.0))
    shifts = response.shift_mw(np.array([50.0, 100.0, 150.0, 250.0]))
    np.testing.assert_allclose(shifts, [-10.0, 0.0, 0.0, 10.0])


def test_missing_threshold_price_is_rejected() -> None:
    hourly, offers = _toy_data()
    other = OfferResponseConfig(True, 4, 250.0, 5)
    with pytest.raises(ValueError, match="250"):
        calibrate_offer_response(hourly, offers, other)


def test_real_offers_rise_with_residual_demand(
    market: CalibratedMarket,
) -> None:
    shifts = np.asarray(market.offer_response.shifts_mw)
    assert shifts[-1] - shifts[0] > 500.0
    assert np.corrcoef(np.arange(len(shifts)), shifts)[0, 1] > 0.9
