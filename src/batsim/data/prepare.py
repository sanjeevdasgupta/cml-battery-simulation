"""Turn the downloaded AEMO extracts into hourly model inputs.

AEMO reports every quantity for 5-minute dispatch intervals, stamped
at the end of each interval. Intervals are assigned to the hour in
which they start and averaged, so each hourly value is the mean power
over that hour (MW, equal to MWh in the hour). Only the regular
dispatch run is used, not intervention runs.

Each unit is classified as wind, solar, battery, thermal or other from
AEMO's NEM Registration and Exemption List. Units that left the list
before it was downloaded take a category from their station (see
:func:`classify_units`).
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from batsim.config import DataConfig
from batsim.data.download import FCAS_SERVICES, month_starts

logger = logging.getLogger(__name__)

WIND = "wind"
SOLAR = "solar"
BATTERY = "battery"
THERMAL = "thermal"
OTHER = "other"
UNCLASSIFIED = "unclassified"

CATEGORY_BY_FUEL = {
    "Wind": WIND,
    "Solar": SOLAR,
    "Battery Storage": BATTERY,
    "Fossil": THERMAL,
}
"""Category of each primary fuel source in the registration list."""

REGISTRATION_SHEET = "PU and Scheduled Loads"
INTERVAL = pd.Timedelta(minutes=5)
INTERVALS_PER_HOUR = 12
REGULAR_RUN = 0

HOURLY_FILE = "hourly_inputs.csv"
UNITS_FILE = "units.csv"
COVERAGE_FILE = "coverage.csv"
RENEWABLE_OFFERS_FILE = "renewable_offers.csv"
THERMAL_OFFERS_FILE = "thermal_offers.csv"
THERMAL_OFFER_PRICES = (0.0, 100.0, 300.0, 1000.0, 5000.0)
"""Offer prices (AUD/MWh) at or below which the thermal capacity
offered is recorded for every hour of the offer sample months."""
N_BANDS = 10
COMMITTED_OUTPUT_MW = 1.0
"""A thermal unit generating more than this counts as committed, MW."""


def prepare_inputs(data: DataConfig, project_root: Path) -> None:
    """Build the hourly input file, unit list and coverage report.

    The coverage report describes every hour of the period; the hourly
    input file keeps only complete hours.

    Parameters
    ----------
    data : DataConfig
        Region, data period and file locations.
    project_root : Path
        Project folder; paths in ``data`` are relative to it.
    """
    extracts = project_root / data.raw_folder / "extracts"
    processed = project_root / data.processed_folder
    processed.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(data.period_start)
    end = pd.Timestamp(data.period_end)

    units = classify_units(
        load_registration(project_root / data.registration_file),
        pd.read_parquet(extracts / "unit_details.parquet"),
        data.region,
    )
    unclassified = units.loc[units["category"] == UNCLASSIFIED, "DUID"]
    if len(unclassified):
        logger.warning("unclassified units: %s", ", ".join(unclassified))

    regional = hourly_region_series(
        pd.read_parquet(extracts / "region_summary.parquet"),
        pd.read_parquet(extracts / "prices.parquet"),
        data.region,
        data.neighbour_region,
    )
    links = pd.read_parquet(extracts / "interconnectors.parquet")
    totals = []
    spans = []
    for month in month_starts(start.date(), end.date()):
        dispatch = pd.read_parquet(
            extracts / f"unit_dispatch_{month:%Y-%m}.parquet"
        )
        flows = pd.read_parquet(
            extracts / f"interconnector_flows_{month:%Y-%m}.parquet"
        )
        totals.append(
            interval_unit_totals(dispatch, units).join(
                interval_link_limits(flows, links, data.region), how="outer"
            )
        )
        spans.append(dispatch_span(dispatch))
    unit_intervals = pd.concat(totals)
    forecasts = hourly_forecasts(
        pd.concat(
            [
                pd.read_parquet(
                    extracts / f"predispatch_regionsum_{month:%Y-%m}.parquet"
                )
                for month in month_starts(start.date(), end.date())
            ],
            ignore_index=True,
        )
    )
    span = (
        pd.concat(spans)
        .groupby("DUID")
        .agg(
            first_dispatch=("first_dispatch", "min"),
            last_dispatch=("last_dispatch", "max"),
        )
    )
    units = units.merge(span, on="DUID", how="left")
    # Monthly downloads overlap by the interval ending at midnight.
    unit_intervals = unit_intervals[
        ~unit_intervals.index.duplicated(keep="first")
    ]
    by_hour = unit_intervals.groupby(hour_start(unit_intervals.index)).mean()
    reserve_prices = hourly_reserve_prices(
        pd.concat(
            [
                pd.read_parquet(
                    extracts / f"fcas_prices_{month:%Y-%m}.parquet"
                )
                for month in month_starts(start.date(), end.date())
            ],
            ignore_index=True,
        )
    )
    hourly = (
        regional.join(by_hour, how="outer")
        .join(forecasts, how="left")
        .join(reserve_prices, how="left")
    )
    hourly = hourly.loc[(hourly.index >= start) & (hourly.index < end)]
    hourly.index.name = "hour_start"

    coverage_report(hourly, start, end).to_csv(
        processed / COVERAGE_FILE, index=False
    )
    complete = complete_hours(hourly)
    logger.info("dropped %d incomplete hours", len(hourly) - len(complete))
    complete.round(3).to_csv(processed / HOURLY_FILE)
    units.to_csv(processed / UNITS_FILE, index=False)
    offers = pd.concat(
        [
            renewable_offer_volumes(
                pd.read_parquet(extracts / f"biddayoffer_d_{label}.parquet"),
                pd.read_parquet(extracts / f"bidperoffer_d_{label}.parquet"),
                pd.read_parquet(extracts / f"unit_dispatch_{label}.parquet"),
                units,
            ).assign(month=label)
            for label in data.offer_sample_months
        ],
        ignore_index=True,
    )
    offers.to_csv(processed / RENEWABLE_OFFERS_FILE, index=False)
    thermal = pd.concat(
        [
            thermal_offered_capacity(
                pd.read_parquet(extracts / f"biddayoffer_d_{label}.parquet"),
                pd.read_parquet(extracts / f"bidperoffer_d_{label}.parquet"),
                units,
            )
            for label in data.offer_sample_months
        ]
    )
    thermal.round(1).to_csv(processed / THERMAL_OFFERS_FILE)
    logger.info("wrote %d hours to %s", len(complete), processed / HOURLY_FILE)


def hourly_inputs_path(data: DataConfig, project_root: Path) -> Path:
    """Return the path of the processed hourly inputs.

    Parameters
    ----------
    data : DataConfig
        File locations.
    project_root : Path
        Project folder; paths in ``data`` are relative to it.
    """
    return project_root / data.processed_folder / HOURLY_FILE


def read_hourly_inputs(data: DataConfig, project_root: Path) -> pd.DataFrame:
    """Read the processed hourly inputs.

    Parameters
    ----------
    data : DataConfig
        File locations.
    project_root : Path
        Project folder; paths in ``data`` are relative to it.

    Returns
    -------
    pandas.DataFrame
        Hourly inputs indexed by hour start.
    """
    return pd.read_csv(
        hourly_inputs_path(data, project_root),
        index_col="hour_start",
        parse_dates=True,
    )


def data_period(hourly: pd.DataFrame, data: DataConfig) -> pd.DataFrame:
    """Return the hours of the data period.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs indexed by hour start.
    data : DataConfig
        Data period.
    """
    hours = pd.DatetimeIndex(hourly.index)
    keep = (hours >= pd.Timestamp(data.period_start)) & (
        hours < pd.Timestamp(data.period_end)
    )
    return hourly.loc[keep]


def load_registration(path: Path) -> pd.DataFrame:
    """Read the production units sheet of AEMO's registration list.

    Parameters
    ----------
    path : Path
        The NEM Registration and Exemption List (Excel file).

    Returns
    -------
    pandas.DataFrame
        One row per unit, with column names stripped of spaces.
    """
    registration = pd.read_excel(path, sheet_name=REGISTRATION_SHEET)
    registration.columns = registration.columns.str.strip()
    return registration


def classify_units(
    registration: pd.DataFrame, unit_details: pd.DataFrame, region: str
) -> pd.DataFrame:
    """Assign each unit in the region a category.

    Parameters
    ----------
    registration : pandas.DataFrame
        Registration list with ``Region``, ``DUID``, ``Fuel Source -
        Primary``, ``Max Cap generation (MW)`` and ``Maximum storage
        capacity``.
    unit_details : pandas.DataFrame
        AEMO unit details with ``DUID``, ``REGIONID``, ``STATIONID``
        and ``DISPATCHTYPE``.
    region : str
        Region identifier, for example ``"SA1"``.

    Returns
    -------
    pandas.DataFrame
        Columns ``DUID``, ``STATIONID``, ``DISPATCHTYPE``,
        ``category``, ``classified_by`` (``"registration"``,
        ``"station"`` or ``"none"``), ``capacity_mw`` (maximum
        generation) and ``storage_mwh``.

    Notes
    -----
    Units missing from the registration list take a category from
    their station. Before batteries were registered as single
    bidirectional units, each was split into a generator and a load
    unit; these old units are no longer listed, so any unlisted unit
    at a station with a registered battery is a battery. Other
    unlisted units take the most common category at their station,
    and stay unclassified if there is none or a tie.
    """
    details = (
        unit_details.loc[unit_details["REGIONID"] == region]
        .sort_values("START_DATE")
        .drop_duplicates("DUID", keep="last")[
            ["DUID", "STATIONID", "DISPATCHTYPE"]
        ]
        .astype(str)
    )
    registered = registration.loc[registration["Region"] == region].copy()
    registered["DUID"] = registered["DUID"].astype(str)
    registered["category"] = (
        registered["Fuel Source - Primary"].map(CATEGORY_BY_FUEL).fillna(OTHER)
    )
    registered["capacity_mw"] = pd.to_numeric(
        registered["Max Cap generation (MW)"], errors="coerce"
    )
    registered["storage_mwh"] = pd.to_numeric(
        registered["Maximum storage capacity"], errors="coerce"
    )
    units = details.merge(
        registered[["DUID", "category", "capacity_mw", "storage_mwh"]],
        on="DUID",
        how="left",
    )
    units["classified_by"] = (
        units["category"].notna().map({True: "registration", False: "none"})
    )

    listed = units.dropna(subset=["category"])
    station_category = listed.groupby("STATIONID")["category"].agg(
        _most_common
    )
    battery_stations = listed.loc[
        listed["category"] == BATTERY, "STATIONID"
    ].unique()
    station_category.loc[battery_stations] = BATTERY
    missing = units["category"].isna()
    from_station = units.loc[missing, "STATIONID"].map(station_category)
    units.loc[missing, "category"] = from_station
    units.loc[missing & from_station.notna(), "classified_by"] = "station"
    units["category"] = units["category"].fillna(UNCLASSIFIED)
    return units.sort_values("DUID").reset_index(drop=True)


def hourly_region_series(
    region_summary: pd.DataFrame,
    prices: pd.DataFrame,
    region: str,
    neighbour: str,
) -> pd.DataFrame:
    """Average the regional quantities and prices to hours.

    Parameters
    ----------
    region_summary : pandas.DataFrame
        AEMO regional summary (``DISPATCHREGIONSUM``).
    prices : pandas.DataFrame
        AEMO regional prices (``DISPATCHPRICE``).
    region, neighbour : str
        Simulated region and its neighbour.

    Returns
    -------
    pandas.DataFrame
        Indexed by hour start, with ``demand_mw``,
        ``net_interchange_mw`` (AEMO's net interconnector flow from
        the region), ``semi_scheduled_available_mw``,
        ``semi_scheduled_dispatch_mw``, ``price_aud_per_mwh``,
        ``neighbour_price_aud_per_mwh`` and ``intervals`` (number of
        5-minute intervals found in the hour).
    """
    summary = _regular_run(region_summary)
    summary = summary.loc[summary["REGIONID"] == region]
    regional = _hourly_mean(
        summary,
        {
            "TOTALDEMAND": "demand_mw",
            "NETINTERCHANGE": "net_interchange_mw",
            "UIGF": "semi_scheduled_available_mw",
            "SEMISCHEDULE_CLEAREDMW": "semi_scheduled_dispatch_mw",
        },
    )
    intervals = (
        summary.groupby(hour_start(summary["SETTLEMENTDATE"])).size()
    ).rename("intervals")
    price = _regular_run(prices)
    own = _hourly_mean(
        price.loc[price["REGIONID"] == region], {"RRP": "price_aud_per_mwh"}
    )
    other = _hourly_mean(
        price.loc[price["REGIONID"] == neighbour],
        {"RRP": "neighbour_price_aud_per_mwh"},
    )
    return regional.join([own, other, intervals], how="outer")


def hourly_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Average day-ahead pre-dispatch forecasts to hours.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Pre-dispatch regional forecasts for half hours stamped at their
        end (``DATETIME``), one run per day, with ``TOTALDEMAND``,
        ``SS_WIND_UIGF`` and ``SS_SOLAR_UIGF``.

    Returns
    -------
    pandas.DataFrame
        Indexed by hour start, with ``forecast_demand_mw``,
        ``forecast_wind_available_mw`` and
        ``forecast_solar_available_mw``.
    """
    columns = {
        "TOTALDEMAND": "forecast_demand_mw",
        "SS_WIND_UIGF": "forecast_wind_available_mw",
        "SS_SOLAR_UIGF": "forecast_solar_available_mw",
    }
    frame = forecasts.rename(columns={"DATETIME": "SETTLEMENTDATE"})
    frame = frame.drop_duplicates("SETTLEMENTDATE")
    return _hourly_mean(frame, columns)


def interval_link_limits(
    flows: pd.DataFrame, links: pd.DataFrame, region: str
) -> pd.DataFrame:
    """Sum the region's interconnector limits per interval.

    AEMO reports, for each interconnector and interval, the target
    flow (``MWFLOW``, positive from ``REGIONFROM`` to ``REGIONTO``)
    and the "Calculated export limit applying to energy only"
    (``EXPORTLIMIT``, in the positive direction) and "Calculated
    import limit applying to energy only" (``IMPORTLIMIT``, in the
    negative direction, as a negative flow) (AEMO, MMS Data Model,
    table DISPATCHINTERCONNECTORRES,
    https://visualisations.aemo.com.au/aemo/nemweb/MMSDataModelReport/Electricity/MMS%20Data%20Model%20Report_files/MMS_127.htm).
    Each link's limits are turned into limits on flow into and out of
    the region and summed over the region's links. A limit that would
    force flow in one direction is treated as zero.

    Parameters
    ----------
    flows : pandas.DataFrame
        ``SETTLEMENTDATE``, ``INTERCONNECTORID``, ``INTERVENTION``,
        ``MWFLOW``, ``EXPORTLIMIT`` and ``IMPORTLIMIT``.
    links : pandas.DataFrame
        ``INTERCONNECTORID``, ``REGIONFROM`` and ``REGIONTO``.
    region : str
        Region identifier, for example ``"SA1"``.

    Returns
    -------
    pandas.DataFrame
        Indexed by interval end, with ``import_limit_mw``,
        ``export_limit_mw`` and ``link_import_mw`` (net flow into the
        region over the links, MW).
    """
    ends = links.drop_duplicates("INTERCONNECTORID", keep="last").set_index(
        "INTERCONNECTORID"
    )[["REGIONFROM", "REGIONTO"]]
    frame = _regular_run(flows)
    link = frame["INTERCONNECTORID"]
    from_region = link.map(ends["REGIONFROM"]) == region
    to_region = link.map(ends["REGIONTO"]) == region
    frame = frame.loc[from_region | to_region]
    into_region = to_region.loc[frame.index].to_numpy()
    flow = pd.to_numeric(frame["MWFLOW"]).to_numpy()
    forward = pd.to_numeric(frame["EXPORTLIMIT"]).clip(lower=0.0).to_numpy()
    reverse = (-pd.to_numeric(frame["IMPORTLIMIT"])).clip(lower=0.0).to_numpy()
    totals = pd.DataFrame(
        {
            "SETTLEMENTDATE": pd.to_datetime(frame["SETTLEMENTDATE"]),
            "import_limit_mw": np.where(into_region, forward, reverse),
            "export_limit_mw": np.where(into_region, reverse, forward),
            "link_import_mw": np.where(into_region, flow, -flow),
        }
    )
    return totals.groupby("SETTLEMENTDATE").sum()


def dispatch_span(unit_dispatch: pd.DataFrame) -> pd.DataFrame:
    """Return each unit's first and last interval with non-zero dispatch.

    Parameters
    ----------
    unit_dispatch : pandas.DataFrame
        AEMO unit dispatch (``DISPATCHLOAD``).

    Returns
    -------
    pandas.DataFrame
        ``DUID``, ``first_dispatch`` and ``last_dispatch`` (interval
        ends), for units that dispatched at all.
    """
    dispatch = _regular_run(unit_dispatch)
    cleared = pd.to_numeric(dispatch["TOTALCLEARED"], errors="coerce")
    active = dispatch.loc[cleared.fillna(0.0) != 0.0]
    times = pd.to_datetime(active["SETTLEMENTDATE"])
    return (
        times.groupby(active["DUID"])
        .agg(first_dispatch="min", last_dispatch="max")
        .reset_index()
    )


def renewable_offer_volumes(
    day_offers: pd.DataFrame,
    interval_offers: pd.DataFrame,
    unit_dispatch: pd.DataFrame,
    units: pd.DataFrame,
) -> pd.DataFrame:
    """Return the available wind and solar output offered at each price.

    Each unit offers its output in ten price bands (prices fixed for
    the trading day in ``BIDDAYOFFER_D``, quantities per interval in
    ``BIDPEROFFER_D``). A wind or solar unit can only generate up to
    its availability, so in every interval the bands are filled from
    the cheapest up to the unit's availability (``DISPATCHLOAD``), and
    only that part counts as offered.

    Parameters
    ----------
    day_offers, interval_offers : pandas.DataFrame
        AEMO energy bids: daily band prices and interval band
        quantities.
    unit_dispatch : pandas.DataFrame
        AEMO unit dispatch with ``AVAILABILITY``.
    units : pandas.DataFrame
        Output of ``classify_units``.

    Returns
    -------
    pandas.DataFrame
        ``technology`` (``"wind"`` or ``"solar"``), ``price_aud_per_mwh``
        and ``volume_mwh``, summed over the month for each technology
        and price.
    """
    category = units.set_index("DUID")["category"]
    price_columns = [f"PRICEBAND{band}" for band in range(1, N_BANDS + 1)]
    volume_columns = [f"BANDAVAIL{band}" for band in range(1, N_BANDS + 1)]
    days = _generation_bids(day_offers).drop_duplicates(
        ["SETTLEMENTDATE", "DUID"], keep="last"
    )
    intervals = _generation_bids(interval_offers)
    intervals = intervals.loc[
        intervals["DUID"].map(category).isin([WIND, SOLAR])
    ]
    dispatch = _regular_run(unit_dispatch)[
        ["SETTLEMENTDATE", "DUID", "AVAILABILITY"]
    ].rename(columns={"SETTLEMENTDATE": "INTERVAL_DATETIME"})
    merged = intervals.merge(
        days[["SETTLEMENTDATE", "DUID", *price_columns]],
        on=["SETTLEMENTDATE", "DUID"],
    ).merge(dispatch, on=["INTERVAL_DATETIME", "DUID"])
    prices = merged[price_columns].apply(pd.to_numeric).to_numpy()
    bands = merged[volume_columns].apply(pd.to_numeric).fillna(0.0).to_numpy()
    available = pd.to_numeric(merged["AVAILABILITY"]).fillna(0.0).to_numpy()
    # Fill the bands from the cheapest up to the unit's availability.
    order = np.argsort(prices, axis=1)
    prices = np.take_along_axis(prices, order, axis=1)
    bands = np.take_along_axis(bands, order, axis=1)
    filled_to = np.cumsum(bands, axis=1)
    offered = np.clip(
        np.minimum(filled_to, available[:, None]) - (filled_to - bands),
        0.0,
        None,
    )
    technology = np.repeat(merged["DUID"].map(category).to_numpy(), N_BANDS)
    volumes = pd.DataFrame(
        {
            "technology": technology,
            "price_aud_per_mwh": prices.ravel(),
            "volume_mwh": offered.ravel() / INTERVALS_PER_HOUR,
        }
    )
    volumes = volumes.loc[volumes["volume_mwh"] > 0]
    totals: pd.DataFrame = volumes.groupby(
        ["technology", "price_aud_per_mwh"], as_index=False
    ).agg(volume_mwh=("volume_mwh", "sum"))
    return totals.round({"volume_mwh": 3})


def thermal_offered_capacity(
    day_offers: pd.DataFrame,
    interval_offers: pd.DataFrame,
    units: pd.DataFrame,
) -> pd.DataFrame:
    """Return the thermal capacity offered at or below given prices.

    In every interval, each thermal unit's offer bands are filled from
    the cheapest up to its maximum availability (``MAXAVAIL``); only
    that part counts as offered. The capacity offered at or below each
    price in ``THERMAL_OFFER_PRICES``, and in total, is summed over the
    units, and each hour takes the median over its intervals.

    Parameters
    ----------
    day_offers, interval_offers : pandas.DataFrame
        AEMO energy bids: daily band prices and interval band
        quantities with ``MAXAVAIL``.
    units : pandas.DataFrame
        Output of ``classify_units``.

    Returns
    -------
    pandas.DataFrame
        Indexed by hour start, with ``offered_mw`` and one column
        ``offered_at_or_below_<price>_mw`` per price, MW.
    """
    category = units.set_index("DUID")["category"]
    price_columns = [f"PRICEBAND{band}" for band in range(1, N_BANDS + 1)]
    volume_columns = [f"BANDAVAIL{band}" for band in range(1, N_BANDS + 1)]
    days = _generation_bids(day_offers).drop_duplicates(
        ["SETTLEMENTDATE", "DUID"], keep="last"
    )
    intervals = _generation_bids(interval_offers)
    intervals = intervals.loc[intervals["DUID"].map(category) == THERMAL]
    merged = intervals.merge(
        days[["SETTLEMENTDATE", "DUID", *price_columns]],
        on=["SETTLEMENTDATE", "DUID"],
    )
    prices = merged[price_columns].apply(pd.to_numeric).to_numpy()
    bands = merged[volume_columns].apply(pd.to_numeric).fillna(0.0).to_numpy()
    cap = pd.to_numeric(merged["MAXAVAIL"]).fillna(np.inf).to_numpy()
    order = np.argsort(prices, axis=1)
    prices = np.take_along_axis(prices, order, axis=1)
    bands = np.take_along_axis(bands, order, axis=1)
    filled_to = np.cumsum(bands, axis=1)
    offered = np.clip(
        np.minimum(filled_to, cap[:, None]) - (filled_to - bands), 0.0, None
    )
    by_unit = pd.DataFrame(
        {"offered_mw": offered.sum(axis=1)}
        | {
            _offered_column(price): np.where(
                prices <= price, offered, 0.0
            ).sum(axis=1)
            for price in THERMAL_OFFER_PRICES
        },
        index=pd.DatetimeIndex(pd.to_datetime(merged["INTERVAL_DATETIME"])),
    )
    by_interval = by_unit.groupby(level=0).sum()
    hourly: pd.DataFrame = by_interval.groupby(
        hour_start(by_interval.index)
    ).median()
    hourly.index.name = "hour_start"
    return hourly


def _offered_column(price_aud_per_mwh: float) -> str:
    """Name of the column of capacity offered at or below a price."""
    return f"offered_at_or_below_{price_aud_per_mwh:g}_mw"


def _generation_bids(bids: pd.DataFrame) -> pd.DataFrame:
    """Keep energy bids for generation (not the load side of a battery)."""
    keep = bids["BIDTYPE"] == "ENERGY"
    if "DIRECTION" in bids:
        keep &= bids["DIRECTION"].fillna("GEN") == "GEN"
    return bids.loc[keep]


@dataclasses.dataclass(frozen=True)
class ProcessedData:
    """The processed data files the model is calibrated to.

    Attributes
    ----------
    hourly : pandas.DataFrame
        Hourly inputs indexed by hour start.
    units : pandas.DataFrame
        Unit list with categories, capacities and dispatch dates.
    renewable_offers : pandas.DataFrame
        Available wind and solar output by offer price and month.
    thermal_offers : pandas.DataFrame
        Thermal capacity offered at or below given prices, by hour of
        the offer sample months.
    """

    hourly: pd.DataFrame
    units: pd.DataFrame
    renewable_offers: pd.DataFrame
    thermal_offers: pd.DataFrame


def read_processed(data: DataConfig, project_root: Path) -> ProcessedData:
    """Read all processed data files.

    Parameters
    ----------
    data : DataConfig
        File locations.
    project_root : Path
        Project folder; paths in ``data`` are relative to it.
    """
    return ProcessedData(
        hourly=read_hourly_inputs(data, project_root),
        units=read_units(data, project_root),
        renewable_offers=pd.read_csv(
            project_root / data.processed_folder / RENEWABLE_OFFERS_FILE
        ),
        thermal_offers=pd.read_csv(
            project_root / data.processed_folder / THERMAL_OFFERS_FILE,
            index_col="hour_start",
            parse_dates=True,
        ),
    )


def read_units(data: DataConfig, project_root: Path) -> pd.DataFrame:
    """Read the processed list of units.

    Parameters
    ----------
    data : DataConfig
        File locations.
    project_root : Path
        Project folder; paths in ``data`` are relative to it.

    Returns
    -------
    pandas.DataFrame
        One row per unit, with dispatch dates parsed.
    """
    return pd.read_csv(
        project_root / data.processed_folder / UNITS_FILE,
        parse_dates=["first_dispatch", "last_dispatch"],
    )


def hourly_reserve_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return the hourly prices of reserving capacity to raise and lower.

    The same megawatt of a battery's headroom can be enabled for
    regulation and every contingency service at once, so the price of
    raise (lower) capacity is the sum of the prices of the five raise
    (lower) services.

    Parameters
    ----------
    prices : pandas.DataFrame
        One region's FCAS prices (``<SERVICE>RRP``, AUD/MW/h) per
        dispatch interval.

    Returns
    -------
    pandas.DataFrame
        Indexed by hour start, with ``raise_price_aud_per_mw_h`` and
        ``lower_price_aud_per_mw_h``.
    """
    frame = _regular_run(prices).drop_duplicates("SETTLEMENTDATE")
    values = frame[[f"{s}RRP" for s in FCAS_SERVICES]].apply(
        pd.to_numeric, errors="coerce"
    )
    summed = pd.DataFrame(
        {
            f"{direction}_price_aud_per_mw_h": values[
                [f"{s}RRP" for s in FCAS_SERVICES if s.startswith(prefix)]
            ].sum(axis=1, min_count=1)
            for direction, prefix in (("raise", "RAISE"), ("lower", "LOWER"))
        }
    ).assign(SETTLEMENTDATE=frame["SETTLEMENTDATE"])
    return _hourly_mean(
        summed,
        {
            "raise_price_aud_per_mw_h": "raise_price_aud_per_mw_h",
            "lower_price_aud_per_mw_h": "lower_price_aud_per_mw_h",
        },
    )


def interval_unit_totals(
    unit_dispatch: pd.DataFrame, units: pd.DataFrame
) -> pd.DataFrame:
    """Sum unit availability and dispatch by category per interval.

    Battery charging is recorded as negative dispatch of a
    bidirectional unit, or as positive dispatch of a battery's load
    unit; discharging as positive dispatch of a bidirectional or
    generator unit.

    Parameters
    ----------
    unit_dispatch : pandas.DataFrame
        AEMO unit dispatch (``DISPATCHLOAD``) for the region's units.
    units : pandas.DataFrame
        Output of ``classify_units``.

    Returns
    -------
    pandas.DataFrame
        Indexed by interval end (``SETTLEMENTDATE``), with
        ``wind_available_mw``, ``wind_dispatch_mw``,
        ``solar_available_mw``, ``solar_dispatch_mw``,
        ``thermal_dispatch_mw``, ``battery_charge_mw``,
        ``battery_discharge_mw``, and the batteries' capacity enabled
        to raise and to lower (the largest over the services in each
        direction) and for regulation in each direction,
        ``battery_raise_mw``, ``battery_raise_regulation_mw``,
        ``battery_lower_mw`` and ``battery_lower_regulation_mw``,
        and ``thermal_committed_mw``: the registered capacity of
        thermal units generating more than ``COMMITTED_OUTPUT_MW``.
    """
    dispatch = _regular_run(unit_dispatch).merge(
        units[["DUID", "category", "DISPATCHTYPE", "capacity_mw"]],
        on="DUID",
        how="left",
    )
    cleared = pd.to_numeric(dispatch["TOTALCLEARED"], errors="coerce")
    cleared = cleared.fillna(0.0)
    is_load = dispatch["DISPATCHTYPE"] == "LOAD"
    battery = dispatch["category"] == BATTERY
    charge = cleared.clip(lower=0).where(is_load, -cleared.clip(upper=0))
    discharge = cleared.clip(lower=0).where(~is_load, 0.0)
    columns = {
        "wind_available_mw": _where(dispatch, WIND, "AVAILABILITY"),
        "wind_dispatch_mw": _where(dispatch, WIND, "TOTALCLEARED"),
        "solar_available_mw": _where(dispatch, SOLAR, "AVAILABILITY"),
        "solar_dispatch_mw": _where(dispatch, SOLAR, "TOTALCLEARED"),
        "thermal_dispatch_mw": _where(dispatch, THERMAL, "TOTALCLEARED"),
        "battery_charge_mw": charge.where(battery, 0.0),
        "battery_discharge_mw": discharge.where(battery, 0.0),
        "thermal_committed_mw": pd.to_numeric(dispatch["capacity_mw"])
        .fillna(0.0)
        .where(
            (dispatch["category"] == THERMAL)
            & (cleared > COMMITTED_OUTPUT_MW),
            0.0,
        ),
    } | {
        service: _where(dispatch, BATTERY, service)
        for service in FCAS_SERVICES
    }
    totals = (
        pd.DataFrame(columns)
        .assign(SETTLEMENTDATE=pd.to_datetime(dispatch["SETTLEMENTDATE"]))
        .groupby("SETTLEMENTDATE")
        .sum()
    )
    for direction, prefix in (("raise", "RAISE"), ("lower", "LOWER")):
        services = [s for s in FCAS_SERVICES if s.startswith(prefix)]
        totals[f"battery_{direction}_mw"] = totals[services].max(axis=1)
        totals[f"battery_{direction}_regulation_mw"] = totals[f"{prefix}REG"]
    return totals.drop(columns=list(FCAS_SERVICES))


def coverage_report(
    hourly: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Report, per month, how complete the hourly data are.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs, indexed by hour start, with an ``intervals``
        column.
    start, end : pandas.Timestamp
        Data period, end exclusive.

    Returns
    -------
    pandas.DataFrame
        One row per month: expected hours, hours present, hours with
        all 12 intervals, and the share of hours missing each column.
    """
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    full = hourly.reindex(expected)
    month = expected.to_period("M")
    report = pd.DataFrame(
        {
            "expected_hours": full.groupby(month).size(),
            "complete_hours": (
                full["intervals"].eq(INTERVALS_PER_HOUR).groupby(month).sum()
            ),
        }
    )
    missing = full.drop(columns="intervals").isna().groupby(month).mean()
    report = report.join(missing.add_prefix("missing_share_"))
    report.index = report.index.astype(str)
    return report.rename_axis("month").reset_index()


def complete_hours(hourly: pd.DataFrame) -> pd.DataFrame:
    """Keep the hours with every value and all 12 intervals.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs with an ``intervals`` column.

    Returns
    -------
    pandas.DataFrame
        The rows of ``hourly`` with no missing values and
        ``intervals`` equal to 12.
    """
    full = hourly.notna().all(axis=1) & (
        hourly["intervals"] == INTERVALS_PER_HOUR
    )
    return hourly.loc[full]


def hour_start(settlement: pd.Series | pd.Index) -> pd.DatetimeIndex:
    """Return the start of the hour in which each interval begins.

    AEMO stamps each 5-minute interval at its end, so the interval
    ending at 01:00 belongs to the hour starting at 00:00.
    """
    return pd.DatetimeIndex(pd.to_datetime(settlement) - INTERVAL).floor("h")


def _regular_run(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the regular dispatch run and drop duplicated records."""
    if "INTERVENTION" in frame:
        frame = frame.loc[pd.to_numeric(frame["INTERVENTION"]) == REGULAR_RUN]
    keys = [
        column
        for column in (
            "SETTLEMENTDATE",
            "REGIONID",
            "DUID",
            "INTERCONNECTORID",
        )
        if column in frame
    ]
    return frame.drop_duplicates(subset=keys)


def _hourly_mean(frame: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Average the given columns to hours and rename them."""
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    hourly: pd.DataFrame = values.groupby(
        hour_start(frame["SETTLEMENTDATE"])
    ).mean()
    return hourly.rename(columns=columns)


def _where(dispatch: pd.DataFrame, category: str, column: str) -> pd.Series:
    """Return ``column`` for units of ``category`` and zero otherwise."""
    values = pd.to_numeric(dispatch[column], errors="coerce").fillna(0.0)
    return values.where(dispatch["category"] == category, 0.0)


def _most_common(categories: pd.Series) -> str | None:
    """Return the most common category, or None if there is a tie."""
    counts = categories.value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return None
    return str(counts.index[0])
