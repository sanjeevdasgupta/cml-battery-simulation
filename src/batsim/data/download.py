"""Download the AEMO tables used by the study.

Market tables are downloaded with NEMOSIS (see :mod:`batsim.data`),
and pre-dispatch forecasts directly, from AEMO's market data archive
into a local cache. They are reduced to the simulated region before being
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
import io
import logging
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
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
FCAS_SERVICES = (
    "RAISEREG",
    "RAISE1SEC",
    "RAISE6SEC",
    "RAISE60SEC",
    "RAISE5MIN",
    "LOWERREG",
    "LOWER1SEC",
    "LOWER6SEC",
    "LOWER60SEC",
    "LOWER5MIN",
)
"""AEMO's ten frequency control ancillary services (FCAS), as named in
the dispatch tables."""
FCAS_PRICE_COLUMNS = [
    "SETTLEMENTDATE",
    "REGIONID",
    "INTERVENTION",
    *(f"{service}RRP" for service in FCAS_SERVICES),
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

MMSDM_ARCHIVE_URL = (
    "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/"
    "{year}/MMSDM_{year}_{month:02d}/MMSDM_Historical_Data_SQLLoader/"
)
PREDISPATCH_TABLE = "PREDISPATCHREGIONSUM"
MAX_MMS_COLUMNS = 200
HALF_HOUR = pd.Timedelta(minutes=30)
# Browser-like user agent for requests to AEMO's archive, as NEMOSIS uses.
BROWSER_HEADER = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        " (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}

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
    for month in month_starts(start, end):
        _save_once(
            extracts / f"fcas_prices_{month:%Y-%m}.parquet",
            functools.partial(
                _fcas_price_extract, compile_all_columns, month, data.region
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
    forecast_cache = raw / "predispatch"
    forecast_cache.mkdir(parents=True, exist_ok=True)
    # Each archive month holds the runs made in that month, so together
    # the months cover every day of the period except its first.
    for month in month_starts(start, end):
        _save_once(
            extracts / f"predispatch_regionsum_{month:%Y-%m}.parquet",
            functools.partial(
                _day_ahead_forecasts, month, data.region, forecast_cache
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


def _fcas_price_extract(
    compile_all_columns: Callable[
        [str, datetime.date, datetime.date], pd.DataFrame
    ],
    month: datetime.date,
    region: str,
) -> pd.DataFrame:
    """One month of the region's prices of all ten FCAS services.

    The one-second services, introduced in October 2023, are not among
    NEMOSIS's default columns, so the table is read with every column.
    """
    prices = compile_all_columns("DISPATCHPRICE", month, next_month(month))
    selected = prices.loc[prices["REGIONID"] == region, FCAS_PRICE_COLUMNS]
    return selected.reset_index(drop=True)


def _day_ahead_forecasts(
    month: datetime.date, region: str, cache: Path
) -> pd.DataFrame:
    """Return the region's pre-dispatch forecasts made just before each day.

    Downloads the month's ``PREDISPATCHREGIONSUM`` archive files (every
    pre-dispatch run of the month) into ``cache`` and keeps, for each
    calendar day, the region's forecasts from the run made just before
    the day starts.
    """
    frames = []
    for url in archive_file_urls(month, PREDISPATCH_TABLE):
        path = cache / urllib.parse.unquote(url.rsplit("/", 1)[-1])
        if not path.exists():
            logger.info("downloading %s", path.name)
            _download(url, path)
        frames.append(read_mms_zip(path, {"REGIONID": region}))
    return day_ahead_runs(pd.concat(frames, ignore_index=True), region)


def archive_file_urls(month: datetime.date, table: str) -> list[str]:
    """Return the URLs of a table's files in a month of AEMO's archive.

    AEMO's MMS data model archive keeps each month's tables in
    ``MMSDM_Historical_Data_SQLLoader``; pre-dispatch tables with every
    run are in its ``PREDISP_ALL_DATA`` folder, other tables in
    ``DATA``. Files from August 2024 are named
    ``PUBLIC_ARCHIVE#<TABLE>#FILE<nn>#<YYYYMM>010000.zip``. The folder
    listings are searched for files of ``table``, ``PREDISP_ALL_DATA``
    first.

    Parameters
    ----------
    month : datetime.date
        First day of the month.
    table : str
        Table name, for example ``"PREDISPATCHREGIONSUM"``.

    Returns
    -------
    list of str
        File URLs, sorted.

    Raises
    ------
    RuntimeError
        If neither folder lists a file of the table; the message lists
        what was found.
    """
    base = MMSDM_ARCHIVE_URL.format(year=month.year, month=month.month)
    seen: list[str] = []
    for folder in ("PREDISP_ALL_DATA/", "DATA/"):
        names = _listed_zip_files(_fetch_text(base + folder))
        seen.extend(f"{folder}{name}" for name in names)
        matches = sorted(
            name for name in names if _table_of(name) == table.upper()
        )
        if matches:
            return [base + folder + urllib.parse.quote(m) for m in matches]
    raise RuntimeError(
        f"no {table} files for {month:%Y-%m} in {base}; found: "
        + (", ".join(seen[:40]) or "nothing")
    )


def read_mms_zip(path: Path, equal: dict[str, str]) -> pd.DataFrame:
    """Read the data rows of an AEMO MMS CSV inside a zip file.

    AEMO's MMS CSV files have a header row starting with ``I`` and data
    rows starting with ``D``. Only rows whose columns equal the given
    values are kept, read in chunks to limit memory.

    Parameters
    ----------
    path : Path
        Zip file holding one CSV file.
    equal : dict of str to str
        Column values a row must have to be kept.

    Returns
    -------
    pandas.DataFrame
        Kept rows, all columns as text.
    """
    with zipfile.ZipFile(path) as archive:
        (name,) = [n for n in archive.namelist() if n.upper().endswith(".CSV")]
        with archive.open(name) as raw:
            lines = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            header: list[str] | None = None
            kept = []
            for chunk in pd.read_csv(
                lines,
                header=None,
                dtype=str,
                chunksize=200_000,
                names=range(MAX_MMS_COLUMNS),
            ):
                if header is None:
                    first = chunk.loc[chunk[0] == "I"]
                    header = list(first.iloc[0].dropna())
                rows = chunk.loc[chunk[0] == "D"].iloc[:, : len(header)]
                rows.columns = header
                for column, value in equal.items():
                    rows = rows.loc[rows[column] == value]
                kept.append(rows)
    return pd.concat(kept, ignore_index=True)


def _table_of(file_name: str) -> str:
    """Return the table name in an archive file name."""
    if file_name.upper().startswith("PUBLIC_ARCHIVE#"):
        return file_name.split("#")[1].upper()
    return ""


def _listed_zip_files(listing: str) -> list[str]:
    """Return the zip file names linked from a folder listing."""
    links = re.findall(r'href="([^"]+\.zip)"', listing, flags=re.IGNORECASE)
    return sorted(
        {urllib.parse.unquote(link.rsplit("/", 1)[-1]) for link in links}
    )


def _fetch_text(url: str) -> str:
    """Return a web page's text, or an empty string if it is missing."""
    request = urllib.request.Request(url, headers=BROWSER_HEADER)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            text: str = response.read().decode("utf-8", errors="replace")
            return text
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return ""
        raise


def _download(url: str, path: Path) -> None:
    """Stream a file to ``path``, via a temporary name."""
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers=BROWSER_HEADER)
    with urllib.request.urlopen(request, timeout=600) as response:
        with partial.open("wb") as target:
            shutil.copyfileobj(response, target, length=1 << 20)
    partial.replace(path)


def day_ahead_runs(forecasts: pd.DataFrame, region: str) -> pd.DataFrame:
    """Keep each calendar day's forecasts from the run made just before it.

    Each pre-dispatch run (``PREDISPATCHSEQNO`` and ``RUNNO``) forecasts
    half hours stamped at their end (``DATETIME``), starting with the
    half hour after the run. The run whose first forecast half hour
    ends at 00:30 is the last run before that calendar day starts; its
    forecasts for that day (half hours ending 00:30 to 24:00) are kept.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Pre-dispatch regional forecasts with ``PREDISPATCHSEQNO``,
        ``RUNNO``, ``REGIONID``, ``INTERVENTION`` and ``DATETIME``.
    region : str
        Region identifier, for example ``"SA1"``.

    Returns
    -------
    pandas.DataFrame
        The kept forecasts, with ``DATETIME`` parsed.
    """
    frame = forecasts.loc[forecasts["REGIONID"] == region].copy()
    frame = frame.loc[pd.to_numeric(frame["INTERVENTION"]) == 0]
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"])
    run = ["PREDISPATCHSEQNO", "RUNNO"]
    first = frame.groupby(run)["DATETIME"].transform("min")
    day = (frame["DATETIME"] - HALF_HOUR).dt.floor("D")
    starts_day = first == day + HALF_HOUR
    return frame.loc[starts_day].reset_index(drop=True)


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
