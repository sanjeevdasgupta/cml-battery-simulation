"""Download the AEMO tables used by the study.

All tables are downloaded with NEMOSIS from AEMO's market data archive
into a local cache and reduced to the simulated region before being
saved, as Parquet files, in ``<raw_folder>/extracts``. Tables that are
downloaded month by month are saved one file per month, so an
interrupted download resumes where it stopped: existing extracts are
not downloaded again.

Requires the optional ``data`` dependencies (``uv sync --group data``)
and internet access to AEMO's data archive.
"""

from __future__ import annotations

import datetime
import functools
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from batsim.config import DataConfig

logger = logging.getLogger(__name__)

PRICE_COLUMNS = [
    "SETTLEMENTDATE",
    "REGIONID",
    "INTERVENTION",
    "RRP",
    "RAISE6SECRRP",
    "RAISE60SECRRP",
    "RAISE5MINRRP",
    "RAISEREGRRP",
    "LOWER6SECRRP",
    "LOWER60SECRRP",
    "LOWER5MINRRP",
    "LOWERREGRRP",
]
REGION_COLUMNS = [
    "SETTLEMENTDATE",
    "REGIONID",
    "INTERVENTION",
    "TOTALDEMAND",
    "DISPATCHABLEGENERATION",
    "DISPATCHABLELOAD",
    "NETINTERCHANGE",
    "UIGF",
    "SEMISCHEDULE_CLEAREDMW",
]
UNIT_COLUMNS = [
    "SETTLEMENTDATE",
    "DUID",
    "INTERVENTION",
    "INITIALMW",
    "TOTALCLEARED",
    "AVAILABILITY",
    "SEMIDISPATCHCAP",
    "RAISE1SEC",
    "RAISE6SEC",
    "RAISE60SEC",
    "RAISE5MIN",
    "RAISEREG",
    "LOWER1SEC",
    "LOWER6SEC",
    "LOWER60SEC",
    "LOWER5MIN",
    "LOWERREG",
]

INTERCONNECTOR_COLUMNS = [
    "SETTLEMENTDATE",
    "INTERCONNECTORID",
    "INTERVENTION",
    "MWFLOW",
    "EXPORTLIMIT",
    "IMPORTLIMIT",
]


def download_data(data: DataConfig, project_root: Path) -> None:
    """Download every table needed for calibration and inputs.

    Parameters
    ----------
    data : DataConfig
        Region, data period and offer sample months.
    project_root : Path
        Project folder; ``data.raw_folder`` is relative to it.
    """
    from nemosis import dynamic_data_compiler

    raw = project_root / data.raw_folder
    cache = raw / "nemosis"
    extracts = raw / "extracts"
    cache.mkdir(parents=True, exist_ok=True)
    extracts.mkdir(parents=True, exist_ok=True)
    start = datetime.date.fromisoformat(data.period_start)
    end = datetime.date.fromisoformat(data.period_end)

    def compile_table(
        table: str,
        first: datetime.date,
        stop: datetime.date,
        columns: list[str] | None,
        filters: dict[str, list[str]],
    ) -> pd.DataFrame:
        frame: pd.DataFrame = dynamic_data_compiler(
            nemosis_time(first),
            nemosis_time(stop),
            table,
            str(cache),
            select_columns=columns,
            filter_cols=list(filters) or None,
            filter_values=tuple(filters.values()) or None,
            fformat="parquet",
            keep_csv=False,
        )
        return frame

    def compile_all_columns(
        table: str, first: datetime.date, stop: datetime.date
    ) -> pd.DataFrame:
        # NEMOSIS keeps only its default columns in its own cache
        # format; other columns need every column, read from CSV.
        frame: pd.DataFrame = dynamic_data_compiler(
            nemosis_time(first),
            nemosis_time(stop),
            table,
            str(cache),
            select_columns="all",
            fformat="csv",
            keep_csv=True,
        )
        return frame

    units = _save_once(
        extracts / "unit_details.parquet",
        functools.partial(
            compile_table,
            "DUDETAILSUMMARY",
            start,
            end,
            None,
            {"REGIONID": [data.region]},
        ),
    )
    duids = region_duids(units, data.region)
    logger.info("%d units registered in %s", len(duids), data.region)

    _save_once(
        extracts / "prices.parquet",
        functools.partial(
            compile_table,
            "DISPATCHPRICE",
            start,
            end,
            PRICE_COLUMNS,
            {"REGIONID": [data.region, data.neighbour_region]},
        ),
    )
    _save_once(
        extracts / "region_summary.parquet",
        functools.partial(
            compile_table,
            "DISPATCHREGIONSUM",
            start,
            end,
            REGION_COLUMNS,
            {"REGIONID": [data.region]},
        ),
    )
    for month in month_starts(start, end):
        _save_once(
            extracts / f"unit_dispatch_{month:%Y-%m}.parquet",
            functools.partial(
                compile_table,
                "DISPATCHLOAD",
                month,
                next_month(month),
                UNIT_COLUMNS,
                {"DUID": duids},
            ),
        )
    links = _save_once(
        extracts / "interconnectors.parquet",
        functools.partial(
            compile_table, "INTERCONNECTOR", start, end, None, {}
        ),
    )
    region_links = region_interconnectors(links, data.region)
    logger.info("interconnectors of %s: %s", data.region, region_links)
    for month in month_starts(start, end):
        _save_once(
            extracts / f"interconnector_flows_{month:%Y-%m}.parquet",
            functools.partial(
                _interconnector_extract,
                compile_all_columns,
                month,
                region_links,
            ),
        )
    for label in data.offer_sample_months:
        month = datetime.date.fromisoformat(f"{label}-01")
        for table in ("BIDDAYOFFER_D", "BIDPEROFFER_D"):
            _save_once(
                extracts / f"{table.lower()}_{label}.parquet",
                functools.partial(
                    compile_table,
                    table,
                    month,
                    next_month(month),
                    None,
                    {"DUID": duids, "BIDTYPE": ["ENERGY"]},
                ),
            )
    logger.info("all extracts are in %s", extracts)


def region_duids(unit_details: pd.DataFrame, region: str) -> list[str]:
    """Return every dispatchable unit identifier (DUID) in a region.

    Uses the unit details of the whole data period, so units that
    opened or closed during the period are included.

    Parameters
    ----------
    unit_details : pandas.DataFrame
        Unit details, with columns ``REGIONID`` and ``DUID``.
    region : str
        Region identifier, for example ``"SA1"``.

    Returns
    -------
    list of str
        Sorted unique DUIDs.
    """
    in_region = unit_details.loc[unit_details["REGIONID"] == region, "DUID"]
    return sorted(set(in_region.astype(str)))


def region_interconnectors(links: pd.DataFrame, region: str) -> list[str]:
    """Return the interconnectors with one end in ``region``.

    Parameters
    ----------
    links : pandas.DataFrame
        AEMO interconnector list with ``INTERCONNECTORID``,
        ``REGIONFROM`` and ``REGIONTO``.
    region : str
        Region identifier, for example ``"SA1"``.

    Returns
    -------
    list of str
        Sorted interconnector identifiers.
    """
    touches = (links["REGIONFROM"] == region) | (links["REGIONTO"] == region)
    return sorted(set(links.loc[touches, "INTERCONNECTORID"].astype(str)))


def _interconnector_extract(
    compile_all_columns: Callable[
        [str, datetime.date, datetime.date], pd.DataFrame
    ],
    month: datetime.date,
    links: list[str],
) -> pd.DataFrame:
    """One month of flows and limits of the given interconnectors."""
    flows = compile_all_columns(
        "DISPATCHINTERCONNECTORRES", month, next_month(month)
    )
    selected = flows.loc[
        flows["INTERCONNECTORID"].isin(links), INTERCONNECTOR_COLUMNS
    ]
    return selected.reset_index(drop=True)


def month_starts(
    start: datetime.date, end: datetime.date
) -> list[datetime.date]:
    """Return the first day of every month overlapping [start, end).

    Parameters
    ----------
    start : datetime.date
        First day, inclusive.
    end : datetime.date
        Last day, exclusive.

    Returns
    -------
    list of datetime.date
        First day of each month.
    """
    month = start.replace(day=1)
    months = []
    while month < end:
        months.append(month)
        month = next_month(month)
    return months


def next_month(month: datetime.date) -> datetime.date:
    """Return the first day of the month after ``month``."""
    if month.month == 12:
        return datetime.date(month.year + 1, 1, 1)
    return datetime.date(month.year, month.month + 1, 1)


def nemosis_time(day: datetime.date) -> str:
    """Format midnight at the start of ``day`` as NEMOSIS expects."""
    return f"{day:%Y/%m/%d} 00:00:00"


def _save_once(path: Path, load: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Load and save a table unless its extract already exists."""
    if path.exists():
        logger.info("already downloaded: %s", path.name)
        return pd.read_parquet(path)
    logger.info("downloading: %s", path.name)
    frame = load()
    frame.to_parquet(path)
    return frame
