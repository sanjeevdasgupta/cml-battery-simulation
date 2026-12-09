import numpy as np
import pandas as pd
import pytest

from batsim.data.download import FCAS_SERVICES
from batsim.data.prepare import (
    BATTERY,
    SOLAR,
    THERMAL,
    UNCLASSIFIED,
    WIND,
    classify_units,
    complete_hours,
    coverage_report,
    dispatch_span,
    hour_start,
    hourly_forecasts,
    hourly_region_series,
    hourly_reserve_prices,
    interval_link_limits,
    interval_unit_totals,
    thermal_offered_capacity,
)


def _intervals(first_end: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(first_end, periods=n, freq="5min")


def test_interval_ending_on_the_hour_belongs_to_previous_hour() -> None:
    ends = pd.Series(pd.to_datetime(["2025-01-01 00:05", "2025-01-01 01:00"]))
    starts = hour_start(ends)
    assert list(starts) == [pd.Timestamp("2025-01-01 00:00")] * 2


@pytest.fixture
def registration() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Region": ["SA1"] * 6 + ["VIC1"],
            "DUID": ["HPR1", "WF1", "GT1", "GT2", "HYB1", "HYS1", "X"],
            "Fuel Source - Primary": [
                "Battery Storage",
                "Wind",
                "Fossil",
                "Fossil",
                "Battery Storage",
                "Solar",
                "Wind",
            ],
            "Maximum storage capacity": [194.0, None, None, None, 41.0]
            + [None, None],
            "Max Cap generation (MW)": [150.0, 100.0, 50.0, 50.0, 41.0]
            + [20.0, 10.0],
        }
    )


@pytest.fixture
def unit_details() -> pd.DataFrame:
    rows = [
        ("HPR1", "HORNSDPR", "BIDIRECTIONAL"),
        ("HPRG1", "HORNSDPR", "GENERATOR"),
        ("HPRL1", "HORNSDPR", "LOAD"),
        ("WF1", "WINDY", "GENERATOR"),
        ("GT1", "MIXED", "GENERATOR"),
        ("BAT9", "MIXED2", "BIDIRECTIONAL"),
        ("OLD9", "MIXED2", "GENERATOR"),
        ("GT2", "MIXED2", "GENERATOR"),
        ("DR1", "DEMANDRESP", "LOAD"),
        ("HYB1", "HYBRID", "BIDIRECTIONAL"),
        ("HYS1", "HYBRID", "GENERATOR"),
        ("HYBG1", "HYBRID", "GENERATOR"),
        ("HYBL1", "HYBRID", "LOAD"),
    ]
    frame = pd.DataFrame(rows, columns=["DUID", "STATIONID", "DISPATCHTYPE"])
    frame["REGIONID"] = "SA1"
    frame["START_DATE"] = pd.Timestamp("2024-08-01")
    return frame


def test_units_classified_by_registration_then_station(
    registration: pd.DataFrame, unit_details: pd.DataFrame
) -> None:
    units = classify_units(registration, unit_details, "SA1").set_index("DUID")
    assert units.loc["HPR1", "category"] == BATTERY
    assert units.loc["HPR1", "storage_mwh"] == 194.0
    assert units.loc["HPR1", "capacity_mw"] == 150.0
    assert units.loc["WF1", "category"] == WIND
    # Old split battery units take the category of their station.
    assert units.loc["HPRL1", "category"] == BATTERY
    assert units.loc["HPRL1", "classified_by"] == "station"
    # No registered unit at the station: left unclassified.
    assert units.loc["DR1", "category"] == UNCLASSIFIED
    assert units.loc["GT2", "category"] == THERMAL
    # Old battery units at a station with a battery and a solar farm.
    assert units.loc["HYBG1", "category"] == BATTERY
    assert units.loc["HYBL1", "category"] == BATTERY
    assert units.loc["HYS1", "category"] == SOLAR


def test_battery_charge_and_discharge_signs(
    registration: pd.DataFrame, unit_details: pd.DataFrame
) -> None:
    units = classify_units(registration, unit_details, "SA1")
    end = pd.Timestamp("2025-01-01 00:05")
    dispatch = pd.DataFrame(
        {
            "SETTLEMENTDATE": [end] * 4,
            "DUID": ["HPR1", "HPRL1", "HPRG1", "WF1"],
            "INTERVENTION": [0, 0, 0, 0],
            "TOTALCLEARED": [-50.0, 20.0, 30.0, 80.0],
            "AVAILABILITY": [0.0, 0.0, 0.0, 100.0],
        }
    )
    totals = interval_unit_totals(_no_reserves(dispatch), units).loc[end]
    # Bidirectional unit at -50 MW and load unit at 20 MW are charging.
    assert totals["battery_charge_mw"] == pytest.approx(70.0)
    assert totals["battery_discharge_mw"] == pytest.approx(30.0)
    assert totals["wind_dispatch_mw"] == pytest.approx(80.0)
    assert totals["wind_available_mw"] == pytest.approx(100.0)


def test_intervention_runs_are_ignored(
    registration: pd.DataFrame, unit_details: pd.DataFrame
) -> None:
    units = classify_units(registration, unit_details, "SA1")
    end = pd.Timestamp("2025-01-01 00:05")
    dispatch = pd.DataFrame(
        {
            "SETTLEMENTDATE": [end, end],
            "DUID": ["WF1", "WF1"],
            "INTERVENTION": [0, 1],
            "TOTALCLEARED": [80.0, 10.0],
            "AVAILABILITY": [100.0, 100.0],
        }
    )
    totals = interval_unit_totals(_no_reserves(dispatch), units).loc[end]
    assert totals["wind_dispatch_mw"] == pytest.approx(80.0)


def test_committed_thermal_capacity_counts_generating_units(
    registration: pd.DataFrame, unit_details: pd.DataFrame
) -> None:
    units = classify_units(registration, unit_details, "SA1")
    end = pd.Timestamp("2025-01-01 00:05")
    dispatch = _no_reserves(
        pd.DataFrame(
            {
                "SETTLEMENTDATE": [end, end],
                "DUID": ["GT1", "GT2"],
                "INTERVENTION": [0, 0],
                "TOTALCLEARED": [50.0, 0.0],
                "AVAILABILITY": [100.0, 100.0],
            }
        )
    )
    totals = interval_unit_totals(dispatch, units).loc[end]
    capacity = units.set_index("DUID")["capacity_mw"]
    assert totals["thermal_committed_mw"] == pytest.approx(capacity["GT1"])


def test_battery_reserves_take_the_largest_service(
    registration: pd.DataFrame, unit_details: pd.DataFrame
) -> None:
    units = classify_units(registration, unit_details, "SA1")
    end = pd.Timestamp("2025-01-01 00:05")
    dispatch = _no_reserves(
        pd.DataFrame(
            {
                "SETTLEMENTDATE": [end, end],
                "DUID": ["HPR1", "WF1"],
                "INTERVENTION": [0, 0],
                "TOTALCLEARED": [0.0, 80.0],
                "AVAILABILITY": [0.0, 100.0],
            }
        )
    ).assign(
        RAISEREG=[10.0, 0.0], RAISE6SEC=[40.0, 5.0], LOWER60SEC=[25.0, 0.0]
    )
    totals = interval_unit_totals(dispatch, units).loc[end]
    assert totals["battery_raise_mw"] == pytest.approx(40.0)
    assert totals["battery_raise_regulation_mw"] == pytest.approx(10.0)
    assert totals["battery_lower_mw"] == pytest.approx(25.0)
    assert totals["battery_lower_regulation_mw"] == pytest.approx(0.0)


def test_reserve_prices_sum_the_services_of_each_direction() -> None:
    ends = pd.date_range("2025-01-01 00:05", periods=12, freq="5min")
    prices = pd.DataFrame(
        {"SETTLEMENTDATE": ends, "REGIONID": "SA1", "INTERVENTION": 0}
        | {f"{service}RRP": 1.0 for service in FCAS_SERVICES}
    ).assign(RAISEREGRRP=np.arange(12.0))
    hourly = hourly_reserve_prices(prices).loc[pd.Timestamp("2025-01-01")]
    assert hourly["raise_price_aud_per_mw_h"] == pytest.approx(4.0 + 5.5)
    assert hourly["lower_price_aud_per_mw_h"] == pytest.approx(5.0)


def _no_reserves(dispatch: pd.DataFrame) -> pd.DataFrame:
    return dispatch.assign(**{service: 0.0 for service in FCAS_SERVICES})


def test_region_series_averaged_to_hours() -> None:
    ends = _intervals("2025-01-01 00:05", 24)
    summary = pd.DataFrame(
        {
            "SETTLEMENTDATE": ends,
            "REGIONID": "SA1",
            "INTERVENTION": 0,
            "TOTALDEMAND": np.r_[np.full(12, 1000.0), np.full(12, 1200.0)],
            "NETINTERCHANGE": 0.0,
            "UIGF": 500.0,
            "SEMISCHEDULE_CLEAREDMW": 450.0,
        }
    )
    prices = pd.concat(
        [
            pd.DataFrame(
                {
                    "SETTLEMENTDATE": ends,
                    "REGIONID": region,
                    "INTERVENTION": 0,
                    "RRP": price,
                }
            )
            for region, price in (("SA1", 50.0), ("VIC1", 40.0))
        ]
    )
    hourly = hourly_region_series(summary, prices, "SA1", "VIC1")
    assert list(hourly["demand_mw"]) == [1000.0, 1200.0]
    assert list(hourly["intervals"]) == [12, 12]
    assert list(hourly["neighbour_price_aud_per_mwh"]) == [40.0, 40.0]


def test_coverage_report_flags_missing_hours() -> None:
    hours = pd.date_range("2025-01-01", periods=48, freq="h")
    hourly = pd.DataFrame(
        {"demand_mw": 1000.0, "intervals": 12}, index=hours
    ).drop(hours[5])
    report = coverage_report(
        hourly, pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-03")
    )
    row = report.iloc[0]
    assert row["expected_hours"] == 48
    assert row["complete_hours"] == 47
    assert row["missing_share_demand_mw"] == pytest.approx(1 / 48)


def test_incomplete_hours_are_dropped() -> None:
    hours = pd.date_range("2025-01-01", periods=3, freq="h")
    hourly = pd.DataFrame(
        {
            "demand_mw": [1000.0, 1000.0, 1000.0],
            "wind_dispatch_mw": [50.0, np.nan, 50.0],
            "intervals": [12, 12, 11],
        },
        index=hours,
    )
    assert list(complete_hours(hourly).index) == [hours[0]]


def test_dispatch_span_ignores_idle_intervals() -> None:
    ends = pd.to_datetime(
        ["2025-01-01 00:05", "2025-01-01 00:10", "2025-01-01 00:15"]
    )
    dispatch = pd.DataFrame(
        {
            "SETTLEMENTDATE": list(ends) * 2,
            "DUID": ["A"] * 3 + ["B"] * 3,
            "INTERVENTION": 0,
            "TOTALCLEARED": [0.0, -5.0, 3.0, 0.0, 0.0, 0.0],
        }
    )
    span = dispatch_span(dispatch).set_index("DUID")
    assert list(span.index) == ["A"]
    assert span.loc["A", "first_dispatch"] == ends[1]
    assert span.loc["A", "last_dispatch"] == ends[2]


def test_link_limits_are_summed_in_each_direction() -> None:
    end = pd.Timestamp("2025-01-01 00:05")
    links = pd.DataFrame(
        {
            "INTERCONNECTORID": ["V-SA", "SA-X", "V-N"],
            "REGIONFROM": ["VIC1", "SA1", "VIC1"],
            "REGIONTO": ["SA1", "X1", "NSW1"],
        }
    )
    flows = pd.DataFrame(
        {
            "SETTLEMENTDATE": [end] * 3,
            "INTERCONNECTORID": ["V-SA", "SA-X", "V-N"],
            "INTERVENTION": 0,
            # V-SA flows 300 MW into SA; SA-X flows 50 MW into SA.
            "MWFLOW": [300.0, -50.0, 999.0],
            "EXPORTLIMIT": [600.0, 150.0, 999.0],
            "IMPORTLIMIT": [-500.0, -100.0, -999.0],
        }
    )
    totals = interval_link_limits(flows, links, "SA1").loc[end]
    # Into SA: 600 on V-SA plus 100 on SA-X; out of SA: 500 plus 150.
    assert totals["import_limit_mw"] == pytest.approx(700.0)
    assert totals["export_limit_mw"] == pytest.approx(650.0)
    assert totals["link_import_mw"] == pytest.approx(350.0)


def test_half_hour_forecasts_are_averaged_to_hours() -> None:
    ends = pd.date_range("2025-01-01 00:30", periods=4, freq="30min")
    forecasts = pd.DataFrame(
        {
            "DATETIME": ends,
            "TOTALDEMAND": ["1000", "1200", "1400", "1400"],
            "SS_WIND_UIGF": ["100", "300", "0", "0"],
            "SS_SOLAR_UIGF": ["0", "0", "50", "70"],
        }
    )
    hourly = hourly_forecasts(forecasts)
    # Half hours ending 00:30 and 01:00 make up the hour from 00:00.
    assert list(hourly.index) == list(
        pd.date_range("2025-01-01", periods=2, freq="h")
    )
    assert list(hourly["forecast_demand_mw"]) == [1100.0, 1400.0]
    assert list(hourly["forecast_wind_available_mw"]) == [200.0, 0.0]
    assert list(hourly["forecast_solar_available_mw"]) == [0.0, 60.0]


def test_thermal_capacity_offered_is_capped_and_split_by_price() -> None:
    bands = range(1, 11)
    day = pd.DataFrame(
        {
            "SETTLEMENTDATE": ["2025-01-01"] * 2,
            "DUID": ["GAS1", "WIND1"],
            "BIDTYPE": "ENERGY",
        }
        | {f"PRICEBAND{b}": [b * 100.0, 0.0] for b in bands}
    )
    intervals = pd.DataFrame(
        {
            "SETTLEMENTDATE": ["2025-01-01"] * 2,
            "DUID": ["GAS1", "WIND1"],
            "BIDTYPE": "ENERGY",
            "INTERVAL_DATETIME": ["2025-01-01 04:05"] * 2,
            "MAXAVAIL": [250.0, 50.0],
        }
        | {f"BANDAVAIL{b}": [100.0, 50.0] for b in bands}
    )
    units = pd.DataFrame(
        {"DUID": ["GAS1", "WIND1"], "category": [THERMAL, WIND]}
    )
    offered = thermal_offered_capacity(day, intervals, units)
    row = offered.loc[pd.Timestamp("2025-01-01 04:00")]
    assert row["offered_mw"] == 250.0
    assert row["offered_at_or_below_100_mw"] == 100.0
    assert row["offered_at_or_below_300_mw"] == 250.0
    assert row["offered_at_or_below_0_mw"] == 0.0
