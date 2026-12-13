from pathlib import Path

import pytest

from batsim.evaluation.schematic import (
    EVENING,
    MIDDAY,
    PRICE_CAP,
    clearing_price,
    save_schematic,
)


def test_clearing_price_is_the_price_of_the_last_offer_needed() -> None:
    offers = [("Wind", 100.0, -50.0), ("Thermal", 100.0, 80.0)]
    assert clearing_price(offers, 50.0) == pytest.approx(-50.0)
    assert clearing_price(offers, 150.0) == pytest.approx(80.0)
    assert clearing_price(offers, 250.0) == pytest.approx(PRICE_CAP)


def test_batteries_raise_the_midday_price_and_lower_the_evening_price() -> (
    None
):
    assert clearing_price(MIDDAY, 1750.0) > clearing_price(MIDDAY, 1350.0)
    discharging = (("Battery", 350.0, -1000.0), *EVENING)
    assert clearing_price(discharging, 1350.0) < clearing_price(
        EVENING, 1350.0
    )


def test_save_schematic_writes_a_file(tmp_path: Path) -> None:
    path = save_schematic(tmp_path, "test")
    assert path.name == "test_fig0_bidding_schematic.png"
    assert path.stat().st_size > 0
