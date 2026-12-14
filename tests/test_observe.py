import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from batsim.calibration.market import CalibratedMarket
from batsim.config import SimConfig
from batsim.inputs.days import InputDays
from batsim.observe import AnalystData, observe
from batsim.seeds import SeedBundle
from batsim.simulation.run import SimResult, run_simulation

ROOT = Path(__file__).resolve().parents[1]
ESTIMATORS = ROOT / "src" / "batsim" / "estimators"

# Parts of the package an estimator may use: the observed data, the
# outcome definitions, type aliases and the public market rules
# (offers and how the market clears).
ALLOWED_IMPORTS = {
    "batsim.observe",
    "batsim.outcomes",
    "batsim.types",
    "batsim.market.offers",
    "batsim.market.clearing",
    "batsim.market.period",
}


@pytest.fixture(scope="module")
def config(config: SimConfig) -> SimConfig:
    """The base configuration with one-week periods, to keep tests fast."""
    return dataclasses.replace(
        config, simulation=dataclasses.replace(config.simulation, n_days=7)
    )


@pytest.fixture(scope="module")
def result(
    config: SimConfig, market: CalibratedMarket, days: InputDays
) -> SimResult:
    return run_simulation(config, market, days, SeedBundle.from_seed(4))


@pytest.fixture(scope="module")
def data(result: SimResult, config: SimConfig) -> AnalystData:
    return observe(result, config)


def test_only_observable_fields_exposed() -> None:
    fields = {field.name for field in dataclasses.fields(AnalystData)}
    assert fields == {
        "timestamps",
        "price_aud_per_mwh",
        "price_floor_aud_per_mwh",
        "price_cap_aud_per_mwh",
        "demand_mw",
        "neighbour_price_aud_per_mwh",
        "import_mw",
        "export_mw",
        "wind_available_mw",
        "solar_available_mw",
        "wind_dispatch_mw",
        "solar_dispatch_mw",
        "thermal_dispatch_mw",
        "must_run_mw",
        "battery_names",
        "battery_power_mw",
        "battery_energy_mwh",
        "battery_charge_mw",
        "battery_discharge_mw",
        "offers",
        "bids",
        "import_limit_mw",
        "export_limit_mw",
        "fleet_available",
        "thermal_committed_mw",
        "forecast_demand_mw",
        "forecast_wind_available_mw",
        "forecast_solar_available_mw",
        "raise_price_aud_per_mw_h",
        "lower_price_aud_per_mw_h",
        "battery_raise_mw",
        "battery_lower_mw",
    }


def test_observed_values_match_the_run(
    data: AnalystData, result: SimResult
) -> None:
    np.testing.assert_array_equal(
        data.price_aud_per_mwh, result.price_aud_per_mwh
    )
    np.testing.assert_array_equal(data.curtailment_mw, result.curtailment_mw)
    np.testing.assert_array_equal(
        data.fleet_net_discharge_mw, result.fleet_net_discharge_mw
    )


def test_battery_steps_included_in_offers_and_bids(
    data: AnalystData, result: SimResult
) -> None:
    name = data.battery_names[0]
    offered = np.array(
        [s.quantities_mw[s.owners == name].sum() for s in data.offers]
    )
    bid = np.array(
        [s.quantities_mw[s.owners == name].sum() for s in data.bids]
    )
    np.testing.assert_allclose(offered, result.battery_plan.discharge_mw[:, 0])
    np.testing.assert_allclose(bid, result.battery_plan.charge_mw[:, 0])


def test_observed_data_cannot_change_the_run(
    data: AnalystData, result: SimResult
) -> None:
    with pytest.raises(ValueError):
        data.price_aud_per_mwh[0] = 0.0
    with pytest.raises(ValueError):
        data.offers[0].quantities_mw[0] = 0.0
    assert data.demand_mw is not result.inputs.demand_mw


def _batsim_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return {name for name in names if name.startswith("batsim")}


def test_estimators_import_only_observable_data() -> None:
    for path in ESTIMATORS.glob("*.py"):
        forbidden = {
            name
            for name in _batsim_imports(path)
            if name not in ALLOWED_IMPORTS
            and not name.startswith("batsim.estimators")
        }
        assert not forbidden, f"{path.name} imports {sorted(forbidden)}"


def test_import_check_detects_a_violation(tmp_path: Path) -> None:
    leaky = tmp_path / "leaky.py"
    leaky.write_text("from batsim.simulation.counterfactuals import x\n")
    assert _batsim_imports(leaky) == {"batsim.simulation.counterfactuals"}
