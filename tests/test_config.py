import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

from batsim.config import ConfigError, SimConfig, load_config


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def base_raw(base_config_path: Path) -> dict:
    """The base configuration as parsed YAML, safe to modify."""
    return yaml.safe_load(base_config_path.read_text(encoding="utf-8"))


def test_base_config_loads(config: SimConfig) -> None:
    assert isinstance(config, SimConfig)
    assert len(config.thermal_blocks) == 5
    assert len(config.market.price_caps) == 4


def test_config_is_frozen(config: SimConfig) -> None:
    with pytest.raises(AttributeError):
        config.simulation.n_hours = 1  # type: ignore[misc]


def test_unknown_key_rejected(tmp_path: Path, base_raw: dict) -> None:
    raw = base_raw
    raw["market"]["typo_cap"] = 1.0
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(_write(tmp_path, raw))


def test_missing_key_rejected(tmp_path: Path, base_raw: dict) -> None:
    raw = base_raw
    del raw["batteries"][0]["power_mw"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(_write(tmp_path, raw))


def test_cap_below_floor_rejected(tmp_path: Path, base_raw: dict) -> None:
    raw = base_raw
    raw["market"]["price_floor_aud_per_mwh"] = 30000.0
    with pytest.raises(ConfigError, match="below the floor"):
        load_config(_write(tmp_path, raw))


def test_unsorted_caps_rejected(tmp_path: Path, base_raw: dict) -> None:
    raw = base_raw
    raw["market"]["price_caps"].reverse()
    with pytest.raises(ConfigError, match="increasing date order"):
        load_config(_write(tmp_path, raw))


def test_start_before_first_cap_rejected(
    tmp_path: Path, base_raw: dict
) -> None:
    raw = base_raw
    raw["simulation"]["start"] = "2020-01-01T00:00"
    with pytest.raises(ConfigError, match="before the first price cap"):
        load_config(_write(tmp_path, raw))


@pytest.mark.parametrize(
    ("timestamp", "expected_cap"),
    [
        ("2023-07-01T00:00", 16600.0),
        ("2025-01-15T12:00", 17500.0),
        ("2025-06-30T23:00", 17500.0),
        ("2025-07-01T00:00", 20300.0),
        ("2026-12-08T09:00", 23200.0),
    ],
)
def test_price_cap_by_financial_year(
    config: SimConfig, timestamp: str, expected_cap: float
) -> None:
    market = config.market
    moment = datetime.datetime.fromisoformat(timestamp)
    assert market.price_cap_at(moment) == expected_cap


def test_price_cap_series_matches_scalar(config: SimConfig) -> None:
    market = config.market
    hours = np.arange("2025-06-30T22", "2025-07-01T02", dtype="datetime64[h]")
    caps = market.price_cap_series(hours)
    np.testing.assert_array_equal(caps, [17500.0, 17500.0, 20300.0, 20300.0])


def test_price_cap_before_first_period_raises(config: SimConfig) -> None:
    market = config.market
    with pytest.raises(ValueError, match="no price cap"):
        market.price_cap_at(datetime.datetime(2020, 1, 1))


def test_battery_derived_quantities(config: SimConfig) -> None:
    bat = config.batteries[0]
    assert bat.one_way_efficiency == pytest.approx(0.85**0.5)
    # q = 0.1 * 10 / 300
    assert bat.quadratic_degradation_aud_per_mw2h == pytest.approx(
        0.1 * 10.0 / 300.0
    )
