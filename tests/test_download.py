import datetime

import pandas as pd

from batsim.data.download import (
    month_starts,
    nemosis_time,
    next_month,
    region_duids,
)


def test_month_starts_cover_partial_months() -> None:
    months = month_starts(
        datetime.date(2024, 11, 15), datetime.date(2025, 2, 1)
    )
    assert months == [
        datetime.date(2024, 11, 1),
        datetime.date(2024, 12, 1),
        datetime.date(2025, 1, 1),
    ]


def test_next_month_crosses_year_end() -> None:
    assert next_month(datetime.date(2024, 12, 1)) == datetime.date(2025, 1, 1)


def test_nemosis_time_format() -> None:
    assert nemosis_time(datetime.date(2024, 8, 1)) == "2024/08/01 00:00:00"


def test_region_duids_selects_region_without_duplicates() -> None:
    unit_details = pd.DataFrame(
        {
            "REGIONID": ["SA1", "SA1", "VIC1", "SA1"],
            "DUID": ["B", "A", "C", "A"],
        }
    )
    assert region_duids(unit_details, "SA1") == ["A", "B"]
