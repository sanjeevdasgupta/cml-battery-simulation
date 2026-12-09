import datetime
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from batsim.data import download
from batsim.data.download import (
    archive_file_urls,
    day_ahead_runs,
    month_starts,
    nemosis_time,
    next_month,
    read_mms_zip,
    region_duids,
    region_interconnectors,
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


def test_region_interconnectors_have_one_end_in_the_region() -> None:
    links = pd.DataFrame(
        {
            "INTERCONNECTORID": ["V-SA", "N-Q", "SA-N"],
            "REGIONFROM": ["VIC1", "NSW1", "SA1"],
            "REGIONTO": ["SA1", "QLD1", "NSW1"],
        }
    )
    assert region_interconnectors(links, "SA1") == ["SA-N", "V-SA"]


def test_day_ahead_runs_keep_the_run_just_before_each_day() -> None:
    rows = []
    # Run 1 starts forecasting at 00:30 on 1 January; run 2 at 12:30.
    for seq, first in (
        ("2024123142", "2025-01-01 00:30"),
        ("2025010117", "2025-01-01 12:30"),
    ):
        for end in pd.date_range(first, "2025-01-02 04:00", freq="30min"):
            rows.append((seq, "1", end))
    forecasts = pd.DataFrame(
        rows, columns=["PREDISPATCHSEQNO", "RUNNO", "DATETIME"]
    ).assign(REGIONID="SA1", INTERVENTION="0")
    forecasts = pd.concat(
        [forecasts, forecasts.assign(REGIONID="VIC1")], ignore_index=True
    )
    kept = day_ahead_runs(forecasts, "SA1")
    # The 48 half hours of 1 January (ending 00:30 to 24:00), from run 1.
    assert len(kept) == 48
    assert set(kept["PREDISPATCHSEQNO"]) == {"2024123142"}
    assert kept["DATETIME"].max() == pd.Timestamp("2025-01-02 00:00")


def test_archive_files_are_found_in_the_folder_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = (
        '<a href="/x/PUBLIC_ARCHIVE%23PREDISPATCHREGIONSUM%23FILE01%23'
        '202501010000.zip">a</a>'
        '<a href="/x/PUBLIC_ARCHIVE%23PREDISPATCHPRICE%23FILE01%23'
        '202501010000.zip">b</a>'
    )
    pages = {"PREDISP_ALL_DATA/": listing, "DATA/": ""}
    monkeypatch.setattr(
        download,
        "_fetch_text",
        lambda url: next(v for k, v in pages.items() if url.endswith(k)),
    )
    urls = archive_file_urls(datetime.date(2025, 1, 1), "PREDISPATCHREGIONSUM")
    assert len(urls) == 1
    assert urls[0].endswith(
        "MMSDM_2025_01/MMSDM_Historical_Data_SQLLoader/PREDISP_ALL_DATA/"
        "PUBLIC_ARCHIVE%23PREDISPATCHREGIONSUM%23FILE01%23202501010000.zip"
    )
    pages["PREDISP_ALL_DATA/"] = ""
    with pytest.raises(RuntimeError, match="no PREDISPATCHREGIONSUM"):
        archive_file_urls(datetime.date(2025, 1, 1), "PREDISPATCHREGIONSUM")


def test_mms_zip_keeps_matching_data_rows(tmp_path: Path) -> None:
    text = (
        "C,NEMP.WORLD,PREDISPATCH\n"
        "I,PREDISPATCH,REGION_SOLUTION,9,REGIONID,TOTALDEMAND\n"
        "D,PREDISPATCH,REGION_SOLUTION,9,SA1,1500\n"
        "D,PREDISPATCH,REGION_SOLUTION,9,VIC1,5000\n"
        "C,END OF REPORT,4\n"
    )
    path = tmp_path / "file.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("file.CSV", text)
    rows = read_mms_zip(path, {"REGIONID": "SA1"})
    assert list(rows["TOTALDEMAND"]) == ["1500"]
