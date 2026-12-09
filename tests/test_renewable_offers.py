import numpy as np
import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.calibration.renewables import (
    calibrate_renewable_offers,
    tranche_prices,
)
from batsim.data.prepare import renewable_offer_volumes


def test_tranche_prices_are_weighted_quantiles() -> None:
    prices = np.array([-1000.0, -30.0, 50.0])
    volumes = np.array([40.0, 40.0, 20.0])
    # Midpoints of four tranches: 12.5, 37.5, 62.5 and 87.5 MWh.
    np.testing.assert_allclose(
        tranche_prices(prices, volumes, 4), [-1000.0, -1000.0, -30.0, 50.0]
    )


def test_each_technology_gets_its_own_curve() -> None:
    volumes = pd.DataFrame(
        {
            "technology": ["wind", "wind", "solar"],
            "price_aud_per_mwh": [-1000.0, -20.0, -5.0],
            "volume_mwh": [10.0, 30.0, 5.0],
        }
    )
    offers = calibrate_renewable_offers(volumes, 2)
    assert offers.wind_prices_aud_per_mwh == (-1000.0, -20.0)
    assert offers.solar_prices_aud_per_mwh == (-5.0, -5.0)


def _units() -> pd.DataFrame:
    return pd.DataFrame(
        {"DUID": ["WF1", "GT1"], "category": ["wind", "thermal"]}
    )


def test_bands_are_filled_up_to_availability() -> None:
    day = pd.DataFrame(
        {
            "SETTLEMENTDATE": pd.Timestamp("2025-01-01"),
            "DUID": ["WF1", "GT1"],
            "BIDTYPE": "ENERGY",
            "DIRECTION": "GEN",
            **{
                f"PRICEBAND{b}": [-1000.0 + 100 * b, 50.0]
                for b in range(1, 11)
            },
        }
    )
    interval = pd.DataFrame(
        {
            "SETTLEMENTDATE": pd.Timestamp("2025-01-01"),
            "DUID": ["WF1", "GT1"],
            "BIDTYPE": "ENERGY",
            "DIRECTION": "GEN",
            "INTERVAL_DATETIME": pd.Timestamp("2025-01-01 04:05"),
            **{f"BANDAVAIL{b}": [30.0, 100.0] for b in range(1, 11)},
        }
    )
    dispatch = pd.DataFrame(
        {
            "SETTLEMENTDATE": pd.Timestamp("2025-01-01 04:05"),
            "DUID": ["WF1", "GT1"],
            "INTERVENTION": 0,
            "AVAILABILITY": [75.0, 100.0],
        }
    )
    volumes = renewable_offer_volumes(day, interval, dispatch, _units())
    # 75 MW available fills bands 1 and 2 (30 MW each) and half of
    # band 3, for one 5-minute interval; the thermal unit is ignored.
    assert set(volumes["technology"]) == {"wind"}
    np.testing.assert_allclose(
        volumes["price_aud_per_mwh"], [-900.0, -800.0, -700.0]
    )
    np.testing.assert_allclose(
        volumes["volume_mwh"], np.array([30.0, 30.0, 15.0]) / 12, atol=1e-3
    )


def test_calibrated_curves_rise_and_start_near_the_floor(
    market: CalibratedMarket,
) -> None:
    for curve in (
        market.renewables.wind_prices_aud_per_mwh,
        market.renewables.solar_prices_aud_per_mwh,
    ):
        assert list(curve) == sorted(curve)
        assert curve[0] < -900.0
        assert len(curve) == 10
    with pytest.raises(ValueError):
        tranche_prices(np.array([1.0]), np.array([1.0]), 0)
