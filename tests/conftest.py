"""Fixtures shared by all tests."""

from pathlib import Path

import pytest

from batsim.calibration.market import CalibratedMarket, calibrate_market
from batsim.config import SimConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG_PATH = PROJECT_ROOT / "config" / "base.yaml"


@pytest.fixture(scope="session")
def base_config_path() -> Path:
    """Path of the base configuration file."""
    return BASE_CONFIG_PATH


@pytest.fixture(scope="session")
def config() -> SimConfig:
    """The base configuration, loaded once for all tests."""
    return load_config(BASE_CONFIG_PATH)


@pytest.fixture(scope="session")
def market(config: SimConfig) -> CalibratedMarket:
    """Market components calibrated to the committed hourly data."""
    return calibrate_market(config, PROJECT_ROOT)
