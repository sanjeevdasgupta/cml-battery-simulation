from pathlib import Path

import pytest
import yaml

from batsim.config import ConfigError, SimConfig, load_config

BASE = Path(__file__).resolve().parents[1] / "config" / "base.yaml"


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _base_raw() -> dict:
    return yaml.safe_load(BASE.read_text(encoding="utf-8"))


def test_base_config_loads() -> None:
    config = load_config(BASE)
    assert isinstance(config, SimConfig)
    assert len(config.thermal_blocks) == 5
    assert config.market.price_cap_aud_per_mwh == 20300.0


def test_config_is_frozen() -> None:
    config = load_config(BASE)
    with pytest.raises(AttributeError):
        config.simulation.n_hours = 1  # type: ignore[misc]


def test_unknown_key_rejected(tmp_path: Path) -> None:
    raw = _base_raw()
    raw["market"]["typo_cap"] = 1.0
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(_write(tmp_path, raw))


def test_missing_key_rejected(tmp_path: Path) -> None:
    raw = _base_raw()
    del raw["batteries"][0]["power_mw"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(_write(tmp_path, raw))


def test_invalid_value_rejected(tmp_path: Path) -> None:
    raw = _base_raw()
    raw["market"]["price_floor_aud_per_mwh"] = 30000.0
    with pytest.raises(ConfigError, match="floor"):
        load_config(_write(tmp_path, raw))


def test_battery_derived_quantities() -> None:
    bat = load_config(BASE).batteries[0]
    assert bat.one_way_efficiency == pytest.approx(0.85**0.5)
    # q = 0.1 * 10 / 300
    assert bat.quadratic_degradation_aud_per_mw2h == pytest.approx(
        0.1 * 10.0 / 300.0
    )
