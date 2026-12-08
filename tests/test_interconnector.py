import dataclasses

import numpy as np
import pandas as pd
import pytest

from batsim.calibration.interconnector import calibrate_interconnector
from batsim.config import DataConfig, InterconnectorConfig, SimConfig
from batsim.market.clearing import clear_market
from batsim.market.offers import (
    INTERCONNECTOR,
    InterconnectorLink,
    PriceSteps,
    combine,
    interconnector_steps,
)

LINK = InterconnectorLink(
    import_limit_mw=600.0,
    export_limit_mw=500.0,
    import_margin_aud_per_mwh=5.0,
    export_margin_aud_per_mwh=3.0,
)
FLOOR, CAP = -1000.0, 20300.0


def test_steps_are_priced_around_the_neighbour_price() -> None:
    offers, bids = interconnector_steps(LINK, 80.0, FLOOR, CAP)
    assert offers.prices_aud_per_mwh[0] == 85.0
    assert offers.quantities_mw[0] == 600.0
    assert bids.prices_aud_per_mwh[0] == 77.0
    assert bids.quantities_mw[0] == 500.0
    assert set(offers.owners) == set(bids.owners) == {INTERCONNECTOR}


def test_steps_stay_within_price_limits() -> None:
    offers, bids = interconnector_steps(LINK, CAP, FLOOR, CAP)
    assert offers.prices_aud_per_mwh[0] == CAP
    offers, bids = interconnector_steps(LINK, FLOOR, FLOOR, CAP)
    assert bids.prices_aud_per_mwh[0] == FLOOR


def _local(price: float, quantity: float) -> PriceSteps:
    return PriceSteps(
        np.array([price]), np.array([quantity]), np.array(["local"])
    )


def test_cheap_neighbour_is_imported_up_to_the_limit() -> None:
    offers, bids = interconnector_steps(LINK, 50.0, FLOOR, CAP)
    result = clear_market(
        1000.0, 0.0, combine([offers, _local(200.0, 1000.0)]), bids, FLOOR, CAP
    )
    # 600 MW imported at 55, the remaining 400 MW from local supply.
    assert result.price_aud_per_mwh == 200.0
    assert result.offer_dispatch_mw[0] == pytest.approx(600.0)


def test_surplus_is_exported_at_the_neighbour_price() -> None:
    offers, bids = interconnector_steps(LINK, 50.0, FLOOR, CAP)
    result = clear_market(
        300.0, 0.0, combine([offers, _local(-30.0, 600.0)]), bids, FLOOR, CAP
    )
    # 300 MW of local surplus is exported, below the export limit, so
    # the export bid sets the price.
    assert result.bid_dispatch_mw[0] == pytest.approx(300.0)
    assert result.price_aud_per_mwh == pytest.approx(47.0)


def test_negative_limits_are_rejected() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(LINK, import_limit_mw=-1.0)


@pytest.fixture
def data(config: SimConfig) -> DataConfig:
    return dataclasses.replace(
        config.data, period_start="2025-01-01", period_end="2025-01-02"
    )


def test_calibration_uses_extremes_and_unconstrained_gaps(
    data: DataConfig,
) -> None:
    hours = pd.date_range("2025-01-01", periods=6, freq="h")
    hourly = pd.DataFrame(
        {
            # Imports are negative interchange; -800 and +700 are the
            # largest flows, so those hours are constrained.
            "net_interchange_mw": [-800.0, -100.0, -200.0, 100.0, 50.0, 700.0],
            "price_aud_per_mwh": [300.0, 104.0, 106.0, 97.0, 96.0, 10.0],
            "neighbour_price_aud_per_mwh": 100.0,
        },
        index=hours,
    )
    link = calibrate_interconnector(
        hourly, data, InterconnectorConfig(0.8, limit_scale=1.0)
    )
    assert link.import_limit_mw == 800.0
    assert link.export_limit_mw == 700.0
    assert link.import_margin_aud_per_mwh == pytest.approx(5.0)
    assert link.export_margin_aud_per_mwh == pytest.approx(3.5)
    scaled = calibrate_interconnector(
        hourly, data, InterconnectorConfig(0.8, limit_scale=1.2)
    )
    assert scaled.import_limit_mw == pytest.approx(960.0)
